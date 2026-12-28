"""Optional local ppu0015 steady-state schedule for balanced MoBA row tiles.

The compiler supplies the argument ABI and slow-path predicate. The
checked transformation groups logical tiles into CTAs, schedules
the FP4 projection with the first dot and pipelines the steady state.
Unknown code generation or a missing assembler triggers the
compiler schedule for the affected call and subsequent routing.
"""
import hashlib
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

# SHA256 of the whole normalized kernel, including the argument / register ABI.
_DIGEST = {
    (32, 3): 'cc3371939b3af0b59c368d7d80c13e464f82d59ba356d582d078697336851000',
    (64, 3): '25591223e5f430c8a180bd98d718698d9a701b6c8c198d047e4f2c2cc91da1e3',
    (96, 3): '9e240276e1e505df4a04ffe7f2634ba38a86ffad70f9c70d52f3711f1f0a26ba',
    (128, 3): 'e2ee7b843a2276c728ef302f6398d1ea4b2f27b3a289ea3fbe332633d0058f38',
    (160, 3): '752d7c4ed82c77be37c7f7bbd7ade6a212e9956d5b4e1a829f2b2ac0034b17a8',
    (192, 3): '85c6428ed10b7ae1cbf63789bc679898056ddfdf213d8703ebbed7484492318e',
    (224, 3): 'd24f9beeb4d79621353b26238c2f911269046a62736ddf69dd766978ec747785',
    (256, 3): 'eb5e2f12681ed41dc464f434601e748ad10b0b45346af8fcdd2c2b0c6c542e9b',
}
# Each lane retains 32 aligned groups of four registers of expanded K.
_K = ((10, 18, 26, 34), (14, 22, 30, 40), (46, 54, 86, 104), (50, 58, 90, 108),
      (120, 136, 144, 152), (124, 140, 148, 156), (160, 168, 176, 184), (164, 172, 180, 70))
_HELD = ((64, 67, 62, 63, 45, 44, 39, 38), (9, 3, 66, 65, 68, 69, 74, 75))
# Encoded displacements for the eight Q loads in the PPU assembly text.
_DISP = (0, 0x200, 0x400, 0x600, 0x810, 0x814, 0x818, 0x81c)


# The checked kernel ABI enters each panel with SAT (bit 7) and ReLU
# (bit 18) off. Enable both only for the packed signed subtraction.
# SAT prevents negative differences wrapping back to positive values.
_DELTA_ON = 's.or.b32 mode, mode, 0x40080'
_DELTA_OFF = 's.and.b32 mode, mode, 0xfffbff7f'


def _epilogue(y, peak, detail, compact=False):
    """Reduce eight packed pairs, clip to the page window, emit 16+2 bytes."""
    w = _HELD[y]
    a, b, c, d = range(peak, peak + 4)
    h = 102 + y
    pos = 84 + y
    peak_store, detail_store = ('.sign', '.sign') if compact else ('', '.kp2')

    def vmax(r, i, j):
        return f'v.max.i16x2 vreg{r}, vreg{i}, vreg{j}'

    return [
        vmax(a, w[0], w[2]), vmax(b, w[4], w[6]), vmax(c, w[1], w[3]), vmax(d, w[5], w[7]),
        vmax(a, a, b), vmax(c, c, d), vmax(a, a, c),
        f'v.byte.prmt.b32 vreg{b}, vreg{a}, vreg{a}, 0x1032', vmax(h, a, b),
        # For a participating page H > 0. ReLU(S - (H - 255)) is
        # exactly 255 - min(H - S, 255). Negative peaks are never read.
        f'v.add.i16x2 vreg{a}, !sreg11, vreg{h}',
        *(f'v.add.i16x2 vreg{t}, !vreg{a}, vreg{t}' for t in w),
        *(f'v.byte.prmt.b32 vreg{detail+i}, vreg{w[2*i]}, vreg{w[2*i+1]}, 0x6420' for i in range(4)),
        f'vmem.st.b16{peak_store} vreg{h}, [0x0 + vreg{pos} * 0x2] @vreg[6:7]',
        f'vmem.st.b32x4{detail_store} vreg[{detail}:{detail+3}], [0x0 + vreg{pos} * 0x10] @vreg[4:5]',
    ]


def _loop(label, reuse, pieces, compact=False):
    """Double-buffer four Q fragments. Overlap stores with the next panel."""
    q = (128, 192, 132, 232, 196, 220, 236, 224)
    shadow = (248, 80, 240, 200, *q[4:])
    acc = (94, 204, 212, 112)
    # Temporary registers for two independent page reductions.
    detail_b, detail_a, peak_b, peak_a = (244, 76, 188, 228)
    regs = [4, 5, 6, 7, 8, 84, 85, 102, 103, *_HELD[0], *_HELD[1]]
    for r in (*q, *shadow[:4], detail_b, detail_a, peak_b, peak_a, *(r for row in _K for r in row)):
        regs.extend(range(r, r + 4))
    for r in acc:
        regs.extend(range(r, r + 8))
    if len(set(regs)) != len(regs) or max(regs) >= 256:
        raise ValueError('register overlap')
    if pieces != 3 or reuse % 32 or reuse < 32:
        raise ValueError('bad three-way split')

    def load(bank, g, ptr):
        return (f'vmem.ld.b32x4.kp1 vreg[{bank[g]}:{bank[g]+3}], '
                f'[{hex(_DISP[g])} + vreg8 * 0x10] @sreg[{ptr}:{ptr+1}]')

    # ABI on entry. s3 plane base, s4 trip count, s5 permutation, s14 split offset.
    # Use absolute panel offsets before XOR. The loop stops at first + count.
    # Only the compact grid permits a wrapped speculative load. The drain
    # writes the last real panel in s20, never the speculative one in s21.
    entry = [
        's.add.i32 sreg25, sreg5, sreg3',
        's.xor.b32 sreg20, sreg25, sreg14',
        's.xor.b32 sreg21, sreg20, 0x1',
        's.add.i32 sreg24, sreg14, 0x1',
        's.add.i32 sreg4, sreg14, sreg4',
        # The compact grid wraps the load. Other grids terminate the
        # unrolled loop one panel early and skip the last prefetch.
        's.mov.b32 sreg28, 0xff' if compact else 's.add.i32 sreg28, sreg4, 0xffffffff',
        's.mulw.i64.i32 sreg[12:13], sreg21, 0x1200',
        's.add.i64 sreg[12:13], sreg[6:7], sreg[12:13]',
        *(load(q, g, 12) for g in range(8)),
    ]
    a, b = _epilogue(0, peak_a, detail_a, compact), _epilogue(1, peak_b, detail_b, compact)
    for row in (a, b):
        for j in range(10, 17):
            dst, bound, pair = row[j].split(', ')
            row[j] = f'{dst}, {bound}.reuse, {pair}'

    def emit(seq):
        return ''.join('\t' + op.replace(' ', '\t', 1) + '\n' for op in seq)

    def panel(current, following, last=False, drain=False):
        # The two independent packed maxima hide scalar address arithmetic.
        # Only the last slot of the unrolled body may wrap the prefetch.
        body = a[:4] + b[:2] + [
            's.mull.i32 sreg14, sreg20, sreg16', b[2],
            'v.mov.b32 vreg84, sreg14',
            's.add.i32 sreg14, sreg14, sreg8',
            'v.mov.b32 vreg85, sreg14', b[3], a[4],
            's.mov.b32 sreg20, sreg21', a[5], b[4],
            's.add.i32 sreg24, sreg24, 0x1', b[5], a[6], b[6],
        ]
        wrap = last and compact
        if wrap:
            if reuse != 256:
                raise ValueError('unexpected compact panel count')
            body.append('s.and.b32 sreg2, sreg24, sreg28')
        if drain:
            body += [a[7], b[7], a[8], b[8], a[9], b[9]]
        else:
            body += [
                a[7], b[7], f's.xor.b32 sreg21, sreg{2 if wrap else 24}, sreg25', a[8], b[8],
                's.mulw.i64.i32 sreg[18:19], sreg21, 0x1200', a[9],
                's.add.i64 sreg[18:19], sreg[6:7], sreg[18:19]', b[9],
            ]
        body += [_DELTA_ON] + a[10:18] + b[10:18] + [_DELTA_OFF]
        body += a[18:22] + b[18:21]

        # Each group consumes one of the incoming Q loads. Only the first
        # four have separate destinations for the next panel. The last
        # four are reissued strictly after their last use.
        first_dot = len(body)
        for g in range(8):
            # Reorder only independent columns, never the reduction over g.
            columns = (0, 1, 2, 3) if g == 1 else (0, 3, 2, 1)
            for j, column in enumerate(columns):
                r = acc[column]
                dst = f'vreg[{r}:{r+7}]'
                src = f'vreg[{current[g]}:{current[g]+3}]' + ('.reuse' if j < 3 else '')
                k = _K[g][column]
                op = 'v.mma' if g else 'v.mm'
                body.append(f'{op}.f32.f8.e4m3.e4m3.m16n16k32 {dst}, {src}, vreg[{k}:{k+3}]'
                            + (f', {dst}' if g else ''))
                if g == j == 0:
                    body.append(b[21])

        # Capture all 32 FP32 high halves before recycling the accumulators.
        pairs = {}
        for j, r in enumerate(acc):
            for y, held in enumerate(_HELD):
                for i in range(2):
                    pairs[held[2*j+i]] = r + y*2 + i*4
        for reg in (3, 74, 69, 38, 75, 68, 63, 66, 65, 44, 67, 39, 9, 62, 64, 45):
            value = pairs[reg]
            body.append(f'v.byte.prmt.b32 vreg{reg}, vreg{value}, vreg{value+1}, 0x7632')
        if last:
            body.insert(len(body) - 12, f's.cmp.ne.i32 sreg10, sreg24, sreg{4 if compact else 28}')

        # The slots are relative to the first dot. Group g starts at
        # 4*g + 1 for g > 0. One pack follows the first dot.
        loads = (2, 5, 6, 8, 30, 31, 33, 33)
        stores = (5, 12, 6, 41)
        stream = [[] for _ in range(len(body)+1)]
        for g, slot in enumerate(() if drain else loads):
            if current[g] == following[g] and slot < (g+1)*4+1:
                raise ValueError('prefetch would overwrite live Q')
            stream[first_dot+slot].append(load(following, g, 18))
        for slot, op in zip(stores, (a[22], a[23], b[22], b[23])):
            if slot < 2:
                raise ValueError('store before packing')
            stream[first_dot+slot].append(op)

        issued, waited, dots = 8, 0, 0
        instructions = []
        for i, pending in enumerate(stream):
            instructions.extend(pending)
            issued += sum(x.startswith('vmem.ld') for x in pending)
            if i == len(body):
                break
            if body[i].startswith('v.mm'):
                group = dots // 4
                if group >= waited:
                    # On compact grids, group pairs (1,2) and (5,6)
                    # consume adjacent Q fragments with a single wait.
                    waited = group + (2 if compact and group in (1, 5) else 1)
                    instructions.append(f's.wait vldcnt({issued-waited})')
                dots += 1
            instructions.append(body[i])
        if (issued, waited, dots) != (8 if drain else 16, 8, 32):
            raise ValueError('unexpected Q pipeline')
        return emit(instructions)

    # The prologue emitted one panel. The remaining count is 3 mod 4.
    even, odd = panel(q, shadow), panel(shadow, q)
    start = label.rsplit('_', 1)[0] + ('_190' if compact else '_90')
    # Keep the same byte representation through the final pair of rows.
    drain = ['s.mull.i32 sreg14, sreg20, sreg16', 'v.mov.b32 vreg84, sreg14',
             's.add.i32 sreg14, sreg14, sreg8', 'v.mov.b32 vreg85, sreg14']
    drain += a[:10] + b[:10] + [_DELTA_ON] + a[10:18] + b[10:18] + [_DELTA_OFF]
    drain += a[18:] + b[18:] + ['s.wait pipe_flush']
    begin = emit(entry + ['s.cbr ' + start]) + label + ':\n'
    back = emit(['s.cbr.nz sreg10, ' + label])
    if compact:
        return (begin + odd + start + ':\n' + even + odd + panel(q, shadow, True)
                + back + emit(['s.wait vldcnt(0)'] + drain))

    # Enter at slot 3, stop with one even panel left. No speculative
    # load or final memory wait is needed beyond its own eight Q loads.
    return (begin + even + odd + start + ':\n' + even + panel(shadow, q, True)
            + back + panel(q, shadow, drain=True) + emit(drain))


def _prime(head):
    """Project the first 16 K64 fragments in the still-empty expanded K registers.

    The front of the compiler's prologue defines v3 = lane % 8, v38 = lane & 4,
    v44:45 = page base. Keep its plane, identity and output address calculations.
    v8 is the Q lane and s8:9 the first Q panel until the last Q load.
    """
    first = head.index('\tvmem.ld.b32x4')
    stop = head.index('\n', head.index('\tv.cnvt.u64.u32\tvreg[8:9], vreg39', first)) + 1
    setup = [op for op in head[first:stop].splitlines(keepends=True) if not op.startswith('\tvmem.')]
    if 'v.shll.b32\tvreg19, vreg18, 0x8' not in ''.join(setup):
        raise ValueError('unexpected identity fragment')

    acc = (212, 220, 228, 236)
    ops = _projection()
    for y, row in enumerate(_HELD):
        for j, r in enumerate(acc):
            for u in range(2):
                src = r + 2*y + 4*u
                ops.append(f'v.byte.prmt.b32 vreg{row[2*j+u]}, vreg{src}, vreg{src+1}, 0x7632')
    ops += ['s.shra.i32 sreg8, sreg16, 0x1', 's.mov.b32 sreg11, 0xff00ff']
    return head[:first] + ''.join(setup) + ''.join('\t' + op.replace(' ', '\t', 1) + '\n' for op in ops)


_FIRST_Q = (94, 98, 112, 116, 82, 252, 128, 132)
_SECOND_Q = (94, 98, 112, 116, 252, 128, 132, 82)


def _scale_ptr():
    return ['v.mov.b32 vreg9, 0x800',
            'v.madw.i64.i32 vreg[102:103], c0x1, vreg9, vreg[44:45]']


def _project_load(p, lo, hi):
    return [
        f'vmem.ld.b32x4.kp1 {_vec(hi)}, [{hex(128*p)} + vreg3 * 0x10] @vreg[44:45]',
        f'vmem.ld.b32.kp1 vreg{lo}, [{hex(8*p)} + vreg38 * 0x1] @vreg[102:103]',
        f'v.mov.b32 vreg{lo+1}, 0x7f7f7f7f',
    ]


def _projection(depth=9, short=False, early=0):
    # Four K64 projections have independent FP32 outputs. Q is loaded
    # once per K32 group. No extra live ranges cross into the steady state.
    identity = (62, 66, 74, 78)
    partial = (244, 188, 196, 204)
    acc = (212, 220, 228, 236)
    q = _FIRST_Q
    regs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 38, 44, 45, 102, 103]
    for r in (*identity, *q, *(r for row in _K for r in row)):
        regs.extend(range(r, r + 4))
    for r in (*partial, *acc):
        regs.extend(range(r, r + 8))
    if len(set(regs)) != len(regs) or max(regs) >= 256:
        raise ValueError('projection register overlap')

    ops = [
        'v.shll.b32 vreg64, vreg62, 0x8' if short else 'v.shll.b32 vreg12, vreg10, 0x8',
    ]
    if not short:
        ops[:0] = _scale_ptr()
    setup = []
    sources = ((62, 64), (66, 68)) if short else ((10, 12), (18, 19))
    for i, base in enumerate(identity):
        a, b = sources[i % 2]
        words = (a, 0, b, 0) if i < 2 else (0, a, 0, b)
        for j, src in enumerate(words):
            if src != base+j:
                setup.append(f'v.madl.i32 vreg{base+j}, c0x1, vreg{src}, c0x0'
                             if src else f'v.mov.b32 vreg{base+j}, 0x0')
    if not short:
        ops.extend(setup)
        setup.clear()

    def vec(start, size):
        return f'vreg[{start}:{start+size-1}]'

    def where(p):
        g, j = divmod(p, 4)
        return _K[2*g][j], _K[2*g+1][j]

    if short:
        early = 4
    issued, ordinal = early, []

    def prefetch(p):
        nonlocal issued
        if p % 4 == 0 and p//2 >= early:
            for g in (p // 2, p // 2 + 1):
                ops.append(f'vmem.ld.b32x4.kp1 {vec(q[g], 4)}, '
                           f'[{hex(_DISP[g])} + vreg8 * 0x10] @sreg[8:9]')
                issued += 1
        lo, hi = where(p)
        # The compressed operand lives at hi and its scale pair at lo.
        # Both are dead as soon as the four projection MMAs issue.
        if not short or p >= 2:
            ops.extend(_project_load(p, lo, hi))
        else:
            ops.append(f'v.mov.b32 vreg{lo+1}, 0x7f7f7f7f')
        issued += 2
        # Two K pairs precede the first four Q loads on the short path.
        # Both Q0 fragments for p=0,1 must have returned before the dots.
        ordinal.append(max(8, issued) if short else issued)

    if short:
        # Seed Q1 before the last K load. Q0 groups are freed
        # after their fourth dot. v82:85 is free after
        # Q0 group 4. The identity is dead at the end of projection.
        ops.extend([
            's.xor.b32 sreg21, sreg20, 0x1',
            's.add.i32 sreg24, sreg24, 0x1',
            's.mulw.i64.i32 sreg[12:13], sreg21, 0x1200',
            's.add.i64 sreg[12:13], sreg[6:7], sreg[12:13]',
        ])
        q1 = _SECOND_Q
        release = (3, 3, 7, 7, 11, 15, 15, 15)
        for base, ready in zip(q1, release):
            for g, r in enumerate(q):
                if abs(base-r) < 4 and ready < (g//2+1)*4-1:
                    raise ValueError('early Q1 load overlaps Q0')
            if any(abs(base-r) < 4 for r in identity) and ready < 15:
                raise ValueError('early Q1 load overlaps FP4 identity')

    # Schedule identity initialization between the first K loads. It
    # must complete before the first FP4 projection reads the fragments.
    for p in range(depth):
        prefetch(p)
        ops.extend(setup[:4])
        del setup[:4]
    ops.extend(setup)
    for p in range(16):
        f, col = divmod(p, 4)
        lo, hi = where(p)
        count = issued - ordinal[p]
        if not 0 <= count <= 31:
            raise ValueError('invalid K prefetch distance')
        ops.append(f's.wait vldcnt({count})')
        for j, r in enumerate(partial):
            hint = '.reuse' if j < 3 else ''
            ops.append(f'v.mm.mx.f32.f4.m16n16k64.ap0.bp0.bs0 {vec(r, 8)}, '
                       f'{vec(hi, 4)}{hint}, {vec(identity[j], 4)}, {vec(lo, 2)}{hint}')

        if short and p + depth < 16:
            prefetch(p + depth)
        # Keep the upper two elements for each pair, then fill the low
        # half. This is the same order as mx_unfold and pack_fp8 in CUDA.
        for y, out in enumerate((lo, hi)):
            for upper in (True, False):
                for j in (0, 2, 1, 3):
                    src = partial[2*y+j%2] + 2*(j//2) + 4*upper
                    old = 'c0x0' if upper else f'vreg{out+j}'
                    ops.append(f'v.pcnvt.e4m3x2.f32x2.rtte vreg{out+j}, vreg{src}, vreg{src+1}, {old}')
        if not short and p + depth < 16:
            prefetch(p + depth)
        d = vec(acc[col], 8)
        for y, r in enumerate((lo, hi)):
            g = 2*f + y
            op = 'v.mma' if g else 'v.mm'
            ops.append(f'{op}.f32.f8.e4m3.e4m3.m16n16k32 {d}, {vec(q[g], 4)}, {vec(r, 4)}'
                       + (f', {d}' if g else ''))

        if short:
            for g, ready in enumerate(release):
                if p == ready:
                    ops.append(f'vmem.ld.b32x4.kp1 {vec(q1[g], 4)}, '
                               f'[{hex(_DISP[g])} + vreg8 * 0x10] @sreg[12:13]')
                    issued += 1
    return ops


def _emit(ops):
    return ''.join('\t' + op.replace(' ', '\t', 1) + '\n' for op in ops)


def _short_flag(head):
    # Both short kernels have a positive, multiple-of-1024 width. Let
    # the scalar flag load overlap the lane and interval calculations.
    return head[:head.index('\ts.shra.i32\tsreg2, sreg14, 0x1f')] + _emit([
        's.shrl.b32 sreg2, sreg14, 0x4',
        's.mulw.i64.i32 sreg[2:3], sreg2, 0x880',
        's.add.i64 sreg[2:3], sreg[8:9], sreg[2:3]',
        'smem.ld.b32 sreg29, [0x0] @sreg[2:3]',
    ])


def _raw_head(exit_label, shared=False, pages=False):
    # s12 contains the base number of panels, number of longer intervals,
    # and XOR shift. s13 contains the mask, warp count and causal offset.
    ops = []
    if pages:
        # Keep the peak pointer, then use the short-row interval ABI.
        ops += ['s.mov.b32 sreg30, sreg12', 's.mov.b32 sreg31, sreg13',
                's.mov.b32 sreg12, sreg14', 's.mov.b32 sreg13, sreg15',
                's.mov.b32 sreg14, sreg16']
    ops += [
        'v.tid.init vreg8, sreg[36:37]',
        'v.shrl.b32 vreg3, vreg8, 0x5',
        'v.mov.v2s sreg27, vreg3, 0x20',
        'v.and.b32 vreg8, vreg8, 0x1f',
    ]
    if shared:
        # x is CTA-uniform, y is the Q interval owned by this warp.
        # s30 records empty intervals that leave only after publication.
        ops += [
            's.mov.b32 sreg26, sreg38',
            's.bfe.b32 sreg3, sreg13, 0x808',
            's.shll.b32 sreg28, sreg39, 0x2',
            's.add.i32 sreg28, sreg28, sreg27',
            's.cmp.ge.i32 sreg30, sreg28, sreg3',
        ]
    else:
        ops += [
            's.bfe.b32 sreg26, sreg13, 0x808',
            's.mull.i32 sreg26, sreg38, sreg26',
            's.add.i32 sreg26, sreg26, sreg27',
        ]
    # Shared and compressed grids divide 256 panels in fours. Private
    # short grids use pairs to limit the spread between warp trip counts.
    step = 4 if shared or pages else 2
    y = 28 if shared else 39
    ops += [
        's.and.b32 sreg20, sreg12, 0xfff',
        's.bfe.b32 sreg21, sreg12, 0x80c',
        f's.min.i32 sreg22, sreg{y}, sreg21',
        f's.mull.i32 sreg23, sreg{y}, sreg20',
        f's.shll.b32 sreg22, sreg22, {hex(step//2)}',
        's.add.i32 sreg24, sreg23, sreg22',
        's.add.i32 sreg4, sreg24, sreg20',
        f's.add.i32 sreg3, sreg4, {hex(step)}',
        f's.cmp.lt.i32 scc, sreg{y}, sreg21',
        's.csel.b32 sreg4, sreg3, sreg4',
        's.shra.i32 sreg3, sreg13, 0x10',
        's.shll.b32 sreg5, sreg26, 0x4',
        's.add.i32 sreg5, sreg5, sreg3',
    ]
    if not shared and not pages:
        # The 4K launch covers Q[2048:4096]. Earlier rows return IDs
        # directly. Starting at panel 128 avoids launching empty CTAs.
        ops += ['s.cmp.eq.i32 scc, sreg14, 0x400',
                's.mov.b32 sreg3, 0x80', 's.csel.b32 sreg3, sreg3, 0x0',
                's.add.i32 sreg24, sreg24, sreg3', 's.add.i32 sreg4, sreg4, sreg3']
    ops += [
        's.max.i32 sreg24, sreg24, sreg5',
        's.cmp.ge.i32 sreg2, sreg24, sreg4',
        's.wait sldcnt(0)',
        's.cbr.nz sreg29, ' + exit_label,
        's.or.b32 sreg30, sreg30, sreg2' if shared else 's.cbr.nz sreg2, ' + exit_label,
        's.shrl.b32 sreg12, sreg12, 0x14',
        's.shrl.b32 sreg25, sreg26, sreg12',
    ]
    if pages:
        ops += ['s.shrl.b32 sreg2, sreg25, 0x1', 's.xor.b32 sreg25, sreg2, sreg25']
    ops += [
        's.and.b32 sreg13, sreg13, 0xff',
        's.and.b32 sreg25, sreg25, sreg13',
        's.xor.b32 sreg20, sreg24, sreg25',
    ]
    # Private warps form the first two identity fragments directly in
    # their final registers. The packed K loads can then reuse v10 and v18.
    lo, hi, last = (10, 18, 19) if shared or pages else (62, 66, 68)
    if shared:
        # Unused participants still issue a legal first-panel prefetch.
        ops.append('s.and.b32 sreg20, sreg20, 0xff')
    ops += [
        's.shll.b32 sreg19, sreg26, 0x2',
        'v.shrl.b32 vreg13, vreg8, 0x3',
        'v.mov.b32 vreg5, 0x880',
        'v.or.b32 vreg4, sreg19, vreg13',
        'v.madw.i64.i32 vreg[44:45], vreg4, vreg5, sreg[8:9]',
    ]
    lane = ['v.and.b32 vreg3, vreg8, 0x7', 'v.and.b32 vreg38, vreg8, 0x4']
    if not pages and not shared:
        # Start K while the first Q address and the FP4 identity are
        # being formed. The short path builds the identity away from K.
        ops += lane + _scale_ptr()
        for p in range(2):
            ops += _project_load(p, _K[0][p], _K[1][p])[:2]
    if not pages:
        ops += ['s.mulw.i64.i32 sreg[8:9], sreg20, 0x1200',
                's.add.i64 sreg[8:9], sreg[6:7], sreg[8:9]']
        if not shared:
            # First four Q0 groups can issue as soon as v44:45 has
            # captured the K pointer and released the scalar address pair.
            for g, r in enumerate(_FIRST_Q[:4]):
                ops.append(f'vmem.ld.b32x4.kp1 {_vec(r)}, [{hex(_DISP[g])} + vreg8 * 0x10] @sreg[8:9]')
    if pages or shared:
        ops += lane
    ops += [
        'v.and.b32 vreg12, vreg8, 0x3',
        'v.cmp.eq.i32 sreg2, vreg12, vreg13',
        's.mov.b32 sreg17, 0x2',
        f'v.shll.b32 vreg{lo}, sreg17, vreg38',
        f'v.csel.b32 vreg{lo}, vreg{lo}, 0x0, sreg2',
        f'v.shll.b32 vreg{hi}, vreg{lo}, 0x10',
        f'v.shll.b32 vreg{last}, vreg{hi}, 0x8',
        'v.shrl.b32 vreg6, vreg8, 0x2',
    ]
    if pages:
        # Peak is row-major. Interleave four rows and four adjacent
        # pages for contiguous 16-byte detail stores.
        return ops + [
            's.shrl.b32 sreg14, sreg16, 0x4',
            'v.or.b32 vreg15, sreg19, vreg12',
            'v.madl.i32 vreg15, sreg14, vreg6, vreg15',
            'v.and.b32 vreg14, vreg6, 0x4',
            'v.and.b32 vreg6, vreg6, 0x3',
            'v.shll.b32 vreg6, vreg6, 0x2',
            's.shll.b32 sreg19, sreg19, 0x2',
            'v.or.b32 vreg12, sreg19, vreg12',
            'v.or.b32 vreg12, vreg6, vreg12',
            'v.madl.i32 vreg12, sreg14, vreg14, vreg12',
            'v.mov.b32 vreg9, 0x10',
            'v.madw.i64.i32 vreg[4:5], vreg12, vreg9, sreg[10:11]',
            'v.mov.b32 vreg9, 0x2',
            'v.madw.i64.i32 vreg[6:7], vreg15, vreg9, sreg[30:31]',
            's.mulw.i64.i32 sreg[8:9], sreg20, 0x1200',
            's.add.i64 sreg[8:9], sreg[6:7], sreg[8:9]',
        ]
    return ops + [
        # A warp writes 512 bytes at a time across eight rows, each
        # with four adjacent groups of eight signed 16-bit prefixes.
        's.shll.b32 sreg19, sreg19, 0x8',
        'v.shll.b32 vreg6, vreg6, 0x6',
        'v.shll.b32 vreg12, vreg12, 0x4',
        'v.or.b32 vreg12, vreg6, vreg12',
        'v.or.b32 vreg12, sreg19, vreg12',
        'v.mov.b32 vreg9, 0x1',
        'v.madw.i64.i32 vreg[4:5], vreg12, vreg9, sreg[10:11]',
        's.shll.b32 sreg17, sreg14, 0x4',
        's.shll.b32 sreg16, sreg17, 0x1',
    ]


_SHARED_K = tuple(tuple(16 + 16*g + 4*j for j in range(4)) for g in range(8))
_SHARED_DIGEST = '700887bd2e2caad7a252a2222e6333f7d4385a66dc7c0e180a396a5aa33fe60a'


def _vec(r, n=4):
    return f'vreg[{r}:{r+n-1}]'


def _disp(n):
    if not 0 <= n < 16384 or n % 128:
        raise ValueError('invalid shared address')
    return hex(n if n<2048 else 0x800+n//128)


def _shared_prime(exit_label):
    """Distribute K64 projections and consume shared FP8 groups in K order."""
    warps = 4
    # K64 fragment p = warp + warps*i. Each fragment yields two
    # FP8 operands, each 32 lanes x 16 bytes. The CTA writes 16 KiB.
    num = 16 // warps
    identity = (20, 24, 28, 32)
    # The first Q lives in the unused second FP32 accumulator bank.
    # Q1 can be fetched before any cross-warp communication.
    ops = [f'vmem.ld.b32x4.kp1 {_vec(208+4*g)}, [{hex(_DISP[g])} + vreg8 * 0x10] @sreg[8:9]'
           for g in range(8)]
    ops += [
        'v.mov.b32 vreg9, 0x800',
        'v.madw.i64.i32 vreg[14:15], c0x1, vreg9, vreg[44:45]',
        'v.shll.b32 vreg12, vreg10, 0x8',
        's.shll.b32 sreg21, sreg27, 0x3',
        'v.or.b32 vreg3, sreg21, vreg3',
        'v.or.b32 vreg38, sreg21, vreg38',
        's.shll.b32 sreg21, sreg27, 0x6',
        'v.or.b32 vreg9, sreg21, vreg8',
    ]
    for p in range(num):
        t = 48+8*p
        ops.extend([
            f'vmem.ld.b32x4.kp1 {_vec(t)}, [{hex(128*p*warps)} + vreg3 * 0x10] @vreg[44:45]',
            f'vmem.ld.b32.kp1 vreg{t+4}, [{hex(8*p*warps)} + vreg38 * 0x1] @vreg[14:15]',
            f'v.mov.b32 vreg{t+5}, 0x7f7f7f7f',
        ])
    for i, r in enumerate(identity):
        a, b = (18, 19) if i%2 else (10, 12)
        for j, v in enumerate((a,0,b,0) if i<2 else (0,a,0,b)):
            ops.append(f'v.madl.i32 vreg{r+j}, c0x1, vreg{v}, c0x0' if v else f'v.mov.b32 vreg{r+j}, 0x0')
    ops += [
        's.xor.b32 sreg21, sreg20, 0x1',
        's.add.i32 sreg24, sreg24, 0x1',
        's.mulw.i64.i32 sreg[12:13], sreg21, 0x1200',
        's.add.i64 sreg[12:13], sreg[6:7], sreg[12:13]',
    ]
    ops += [f'vmem.ld.b32x4.kp1 {_vec(144+4*g)}, [{hex(_DISP[g])} + vreg8 * 0x10] @sreg[12:13]'
            for g in range(8)]

    def project(p):
        t = 48 + 8*p
        # Eight Q loads follow the last K load.
        step = [f's.wait vldcnt({8+2*(num-p-1)})']
        for j, r in enumerate(identity):
            reuse = '.reuse' if j < 3 else ''
            step.append('v.mm.mx.f32.f4.m16n16k64.ap0.bp0.bs0 '
                        f'{_vec(112-32*(p%2)+8*j,8)}, {_vec(t)}{reuse}, {_vec(r)}, {_vec(t+4,2)}{reuse}')
        return step

    # Alternate between v80:111 and v112:143. Issue the next four
    # projections during conversion and publication of the previous K64.
    ops += project(0)
    for p in range(num):
        pending = project(p+1) if p+1 < num else []
        for y in (0, 1):
            dst = 48 + 8*p + 4*y
            for upper in (1, 0):
                if pending:
                    n = 2*y + 1-upper
                    ops += pending[:2] if n == 0 else [pending[n+1]]
                for j in (0, 2, 1, 3):
                    src = 112-32*(p%2) + 16*y + 8*(j%2) + 2*(j//2) + 4*upper
                    old = 'c0x0' if upper else f'vreg{dst+j}'
                    ops.append(f'v.pcnvt.e4m3x2.f32x2.rtte vreg{dst+j}, vreg{src}, vreg{src+1}, {old}')
            ops.append(f'tsm.st.b32x4 {_vec(dst)}, [{_disp(p*warps*1024+y*512)} + vreg9 * 0x10]')
    ops.extend(['s.wait tsmcnt(0)', 's.blksyn.defer 0x0, 0x0', 's.cbr.nz sreg30, '+exit_label])
    # Begin the first eight FP8 dots while the next eight operands
    # are still in flight. No shared writes follow publication.
    issued = 0
    for g in range(8):
        if g % 2 == 0:
            end = min(g + 4, 8)
            for r in range(issued, end):
                for j in range(4):
                    off = (4*(r//2)+j)*1024 + (r%2)*512
                    ops.append(f'tsm.ld.b32x4 {_vec(_SHARED_K[r][j])}, [{_disp(off)} + vreg8 * 0x10]')
            issued = end
            ops.append(f's.wait tsmcnt({4*(end-g-2)})')
        if g == 0:
            ops.append('s.wait vldcnt(8)')
        for j in range(4):
            q = _vec(208+4*g) + ('.reuse' if j < 3 else '')
            d = _vec(176+8*j, 8)
            code = 'v.mma' if g else 'v.mm'
            ops.append(f'{code}.f32.f8.e4m3.e4m3.m16n16k32 {d}, {q}, {_vec(_SHARED_K[g][j])}'
                       + (f', {d}' if g else ''))
    return ops


def _shared(src, sym):
    if _digest(src, sym) != _SHARED_DIGEST:
        raise ValueError('unrecognized shared_rows code generation')
    head = src[:src.index('; %bb.1:')]
    exit_label = re.search(r's.cbr.nz\s+sreg2, (BB\d+_\d+)', head)[1]
    label = exit_label.rsplit('_', 1)[0] + '_80'
    head = head.replace('.r.vreg_number 208', '.r.vreg_number 240')
    head = head.replace('.r.sreg_number 96', '.r.sreg_number 64')
    if '.r.shared_memory_size 128' not in head or '.c.private_en 0' not in head:
        raise ValueError('unexpected shared storage')
    return (_short_flag(head) + _emit(_raw_head(exit_label, shared=True) + _shared_prime(exit_label))
            + _raw_loop(label, shared=True) + _emit(['s.wait pipe_flush'])
            + src[src.index(exit_label + ':'):])



def _raw_loop(label, shared=False, direct=False):
    """Interleave 32 FP8 dots with the preceding panel's rank stores."""
    # Two FP32 banks alternate between dot and pack/store.
    if shared:
        # K resides in v16:143. The prologue prefetches Q1 into v144:175.
        # Reuse each fragment only after all four consumers issue.
        acc = ((176, 184, 192, 200), (208, 216, 224, 232))
        q = tuple(range(144, 176, 4))
        shadow = q
        pos, keys, count, limit = 9, _SHARED_K, 0, 240
    else:
        # The first bank is the output of _projection.
        acc = ((212, 220, 228, 236), (188, 196, 204, 244))
        q = _SECOND_Q
        # Recycle the four identity vectors as Q shadows. The K scale
        # offsets in v38:39 are dead and become the two store offsets.
        shadow = (62, 66, 74, 78, *q[4:])
        pos, keys, count, limit = 38, _K, 4, 256
    regs = list(range(9)) + [pos, pos+1]
    for r in (*q, *shadow[:count], *(r for row in keys for r in row)):
        regs.extend(range(r, r + 4))
    for row in acc:
        for r in row:
            regs.extend(range(r, r + 8))
    if len(set(regs)) != len(regs) or max(regs) >= limit:
        raise ValueError('raw register overlap')

    def vec(r, n=4):
        return f'vreg[{r}:{r+n-1}]'

    def fetch(i, ptr):
        bank = (shadow, q)[i]
        return [f'vmem.ld.b32x4.kp1 {vec(bank[g])}, [{hex(_DISP[g])} + vreg8 * 0x10] @sreg[{ptr}:{ptr+1}]'
                for g in range(8)]

    def finish(i):
        ops = ['s.mull.i32 sreg14, sreg20, sreg16', f'v.mov.b32 vreg{pos}, sreg14',
               's.add.i32 sreg14, sreg14, sreg17', f'v.mov.b32 vreg{pos+1}, sreg14']
        if direct:
            # The folded E4M3 dot is bounded by 256*448*448. A common
            # factor of 2^-10 keeps its magnitude below 65504. Round to
            # binary16 only when emitting a key. Never scale the MMA.
            for r in acc[i]:
                for v in range(r,r+8):
                    ops.append(f'v.mul.f32 vreg{v}, vreg{v}, 0x3a800000')
        for j, r in enumerate(acc[i]):
            # Pack into the even column of each pair in place. Read
            # elements 4/5 before replacing them with the second row.
            base = acc[i][j & ~1]
            for y in range(2):
                for u in range(2):
                    src = r + 2*y + 4*u
                    dst = base + 4*y + 2*(j % 2) + u
                    if direct:
                        ops.append(f'v.pcnvt.f16x2 vreg{dst}, vreg{src}, vreg{src+1}')
                    else:
                        ops.append(f'v.byte.prmt.b32 vreg{dst}, vreg{src}, vreg{src+1}, 0x7632')
        for j in (0, 2):
            for y in range(2):
                ops.append(f'vmem.st.b32x4.kp2 {vec(acc[i][j]+4*y)}, '
                           f'[{hex(256*j)} + vreg{pos+y} * 0x1] @vreg[4:5]')
        return ops

    # Slots count issued dots. A shared Q destination can be overwritten
    # only after its fourth dot.
    slots = (1, 3, 5, 9, 20, 24, 29, 32)
    if shared:
        slots = (4, 8, 12, 16, 20, 24, 28, 32)
    order = sorted(range(8), key=lambda n: slots[n])
    waits = [max(order.index(j) for j in range(g+1)) + 1 for g in range(8)]
    if any(slots[g] < (g+1)*4 for g in range(count, 8)) or waits[-1] != 8:
        raise ValueError('unsafe raw prefetch order')

    def panel(i, drain=False):
        current = (shadow, q)[i]
        ep = finish(1-i)
        ops = ep[:4] + ['s.mov.b32 sreg20, sreg21', 's.add.i32 sreg24, sreg24, 0x1',
              's.and.b32 sreg2, sreg24, 0xff', 's.xor.b32 sreg21, sreg2, sreg25',
              's.mulw.i64.i32 sreg[18:19], sreg21, 0x1200',
              's.add.i64 sreg[18:19], sreg[6:7], sreg[18:19]']
        # The final panel consumes Q but does not prefetch its successor.
        if drain:
            # Only advance the output, suppress the extra speculative load.
            ops = ep[:4] + ['s.mov.b32 sreg20, sreg21']
        pending = [[] for _ in range(33)]
        if not drain:
            for slot, op in zip(slots, fetch(1-i, 18)):
                pending[slot].append(op)
        for z, op in enumerate(ep[4:]):
            if direct:
                # Issue 32 power-of-two multiplies in the first three
                # slots, then overlap the 16 pair packs and four stores.
                slot = 3*z//32 if z < 32 else 3 + 3*(z-32)//20
            else:
                slot = (32 if shared else 6)*z//20
            pending[slot].append(op)
        issued = 8
        for slot in range(33):
            g, j = divmod(slot, 4)
            for op in pending[slot]:
                ops.append(op)
                issued += int(op.startswith('vmem.ld'))
            if slot == 32:
                break
            if j == 0:
                wait = waits[g]
                ops.append(f's.wait vldcnt({issued-wait})')
            d = vec(acc[i][j], 8)
            a = vec(current[g]) + ('.reuse' if j < 3 else '')
            code = 'v.mma' if g else 'v.mm'
            ops.append(f'{code}.f32.f8.e4m3.e4m3.m16n16k32 {d}, {a}, {vec(keys[g][j])}'
                       + (f', {d}' if g else ''))
        return _emit(ops)

    start = label + '0'
    entry = ['s.cbr ' + start]
    # Each interval contains an even, positive number of panels. Branch
    # before issuing speculative loads for the next panel pair.
    final = label + '1'
    return (_emit(entry) + label + ':\n' + panel(0) + start + ':\n'
            + _emit(['s.add.i32 sreg2, sreg24, 0x1', 's.cmp.eq.i32 sreg10, sreg2, sreg4',
                     's.cbr.nz sreg10, ' + final]) + panel(1) + _emit(['s.cbr ' + label])
            + final + ':\n' + panel(1, drain=True) + _emit(['s.wait vldcnt(0)'] + finish(1)))


_RAW_DIGEST = '5c2bc4bb3e35c7e5ef848908637857933ad43b786e98e475c1cbbc4fbf6f189c'


def _raw(src, sym):
    if _digest(src, sym) != _RAW_DIGEST:
        raise ValueError('unrecognized raw_rows code generation')
    head = src[:src.index('; %bb.1:')]
    exit_label = re.search(r's.cbr.nz\s+sreg2, (BB\d+_\d+)', head)[1]
    base = exit_label.rsplit('_', 1)[0]
    head = head.replace('.r.vreg_number 224', '.r.vreg_number 256')
    head = head.replace('.r.sreg_number 96', '.r.sreg_number 64')
    prime = _raw_head(exit_label) + _projection(depth=6, short=True)
    # The direct grid uses both radix digits. Keep three more mantissa
    # bits for that cutoff. Wider grids retain the signed high words
    # used by the histogram pilot. Both replay boundary ties in FP32.
    tiny, done = base + '_82', base + '_83'
    prime += ['s.cmp.eq.i32 sreg2, sreg14, 0x400', 's.cbr.nz sreg2, ' + tiny]
    return (_short_flag(head) + _emit(prime) + _raw_loop(base + '_80')
            + _emit(['s.cbr ' + done]) + tiny + ':\n'
            + _raw_loop(base + '_85', direct=True) + done + ':\n'
            + _emit(['s.wait pipe_flush']) + src[src.index(exit_label + ':'):])


def _compact_grid(base, exit_label):
    """Use the causal short grid and the existing packed-page pipeline."""
    ops = _raw_head(exit_label, pages=True)
    # _loop adds the panel base to the relative offset and interval.
    ops += ['s.mov.b32 sreg3, 0x0', 's.mov.b32 sreg5, sreg25',
            's.mov.b32 sreg14, sreg24', 's.add.i32 sreg4, sreg4, !sreg24']
    for g in range(4):
        ops.append(f'vmem.ld.b32x4.kp1 {_vec(_FIRST_Q[g])}, [{hex(_DISP[g])} + vreg8 * 0x10] @sreg[8:9]')
    ops += _projection(depth=6, early=4)
    for y, row in enumerate(_HELD):
        for j, r in enumerate((212, 220, 228, 236)):
            for u in range(2):
                src = r + 2*y + 4*u
                ops.append(f'v.byte.prmt.b32 vreg{row[2*j+u]}, vreg{src}, vreg{src+1}, 0x7632')
    ops += ['s.shra.i32 sreg8, sreg16, 0x1', 's.mov.b32 sreg11, 0xff00ff']
    return _emit(ops) + _loop(base + '_180', 256, 3, compact=True)


def _group_warps(head, geom):
    """Map each warp of a CTA to an independent logical tile."""
    start = head.index('\ts.add.i32\tsreg3, sreg2, sreg38')
    tail = head[start:]
    # s38 is blockIdx.x. Read the warp index once, then use the lane
    # (not the full block thread index) for every Q and K operand.
    if tail.count('sreg38') != 3 or tail.count('vreg8, vreg3, 0xfff') != 1:
        raise ValueError('unexpected CTA addressing')
    # The N=256 grid packs either eight or sixteen independent warps
    # per CTA. Decode blockDim.x from the same ABI as _explicit.
    scale = ('\ts.and.b32\tsreg26, sreg36, 0xfe0\n'
             '\ts.shrl.b32\tsreg26, sreg26, 0x5\n'
             '\ts.mull.i32\tsreg26, sreg38, sreg26\n'
             if geom == (256, 3) else '\ts.shll.b32\tsreg26, sreg38, 0x3\n')
    prefix = (
        '\tv.tid.init\tvreg3, sreg[36:37]\n'
        '\tv.shrl.b32\tvreg3, vreg3, 0x5\n'
        '\tv.mov.v2s\tsreg27, vreg3, 0x20\n'
        + scale + '\ts.add.i32\tsreg29, sreg26, sreg27\n'
    )
    tail = tail.replace('sreg38', 'sreg29').replace('vreg8, vreg3, 0xfff', 'vreg8, vreg3, 0x1f')
    return head[:start] + prefix + tail


def _digest(src, sym):
    # A single-entry module places the debug frame directive inside this section.
    src = re.sub(r'(?m)^\s*\.cfi_sections\s+\.debug_frame\s*$', '', src)
    norm = re.sub(r'BB\d+_', 'BB0_', re.sub(r'\.Lfunc_end\d+', '.Lfunc_end0', src.replace(sym, 'row')))
    rows = [s.split(';', 1)[0].strip() for s in norm.splitlines()]
    return hashlib.sha256('\n'.join(filter(None, rows)).encode()).hexdigest()


def _rewrite(src, sym, geom):
    n, pieces = geom
    if _digest(src, sym) != _DIGEST.get(geom):
        raise ValueError(f'unrecognized CUDA register allocation for {n}')
    base = re.search(r'^(BB\d+)_4:', src, re.M)[1]
    head = src[:src.index(base + '_4:')]
    # The Q pipeline and page reductions use extra vector
    # registers. The address setup and exit keep the compiler ABI.
    head = head.replace('.r.vreg_number 224', '.r.vreg_number 256')
    head = head.replace('.r.sreg_number 96', '.r.sreg_number 64')
    # XOR only permutes panels within a complete tile. All split CTAs
    # use the same permutation, so their output sets remain disjoint.
    # Restrict the XOR to a power-of-two range dividing the panel count.
    length = ((n & -n).bit_length() - 1) << 8
    op = 's.bfe.b32\tsreg5, sreg2, ' + hex(length + 3)
    if head.count(op) != 1:
        raise ValueError('unexpected tile order')
    rotation = 's.bfe.b32\tsreg5, sreg2, ' + hex(length + 1)
    head = head.replace(op, rotation + '\n\ts.bfe.b32\tsreg25, sreg2, ' + hex(length + 2) +
                               '\n\ts.xor.b32\tsreg5, sreg5, sreg25')
    if n in (64, 128, 256):
        # Host passes split | (mask << 16) for these three kernels.
        # Limit only the permutation, preserving the absolute interval.
        marker = '; %bb.1:'
        xor = '\ts.xor.b32\tsreg5, sreg5, sreg25\n'
        if head.count(marker) != 1 or head.count(xor) != 1 or 'sreg31' in head:
            raise ValueError('unexpected split ABI')
        head = head.replace(marker, marker + '\n\ts.shrl.b32\tsreg31, sreg15, 0x10\n'
                                            '\ts.and.b32\tsreg15, sreg15, 0xffff')
        head = head.replace(xor, xor + '\ts.and.b32\tsreg5, sreg5, sreg31\n')
    if n == 64:
        # The last 16 K tiles intersect a 4096-query append. A 64-key
        # tile with local index j cannot supply a candidate before
        # query panel 16*j. Keep the CTA grid and split intervals. Limit
        # XOR to a 16-panel group on the affected tiles before trimming.
        marker = '\ts.and.b32\tsreg5, sreg5, sreg31\n'
        done = base + '_720'
        gate = ['s.and.b32 sreg2, sreg31, 0x100',
                's.cmp.eq.i32 sreg2, sreg2, 0x0', 's.cbr.nz sreg2, '+done,
                's.shrl.b32 sreg2, sreg16, 0x6',
                's.add.i32 sreg2, sreg15, !sreg2',
                's.add.i32 sreg2, sreg2, 0x10',
                's.cmp.le.i32 sreg26, sreg2, 0x0', 's.cbr.nz sreg26, '+done,
                's.and.b32 sreg5, sreg5, 0xf',
                's.shll.b32 sreg2, sreg2, 0x4',
                's.add.i32 sreg2, sreg2, !sreg3',
                's.max.i32 sreg2, sreg2, sreg14',
                's.add.i32 sreg4, sreg4, sreg14',
                's.add.i32 sreg4, sreg4, !sreg2',
                's.mov.b32 sreg14, sreg2',
                's.cmp.le.i32 sreg26, sreg4, 0x0',
                's.cbr.nz sreg26, '+base+'_7']
        head = head.replace(marker, marker + _emit(gate) + done + ':\n')
    head = _group_warps(head, geom)
    code = _prime(head) + _loop(base + '_4', n, pieces) + src[src.index(base + '_7:'):]
    if n == 32:
        # Only compact appends supply a negative causal offset in s15.
        label = base + '_170'
        target = re.search(r'\ts.cbr.nz\tsreg2, (BB\d+_\d+)', code)[1]
        guard = _emit(['s.cmp.lt.i32 sreg2, sreg15, 0x0', 's.cbr.nz sreg2, ' + label])
        # The ordinary N=32 path still waits for the uniform flag
        # before its first tile. Compact appends defer it to _raw_head.
        flag = '\tsmem.ld.b32\tsreg2, [0x0] @sreg[4:5]\n'
        wait = '\ts.wait\tsldcnt(0)\n\ts.cmp.ne.i32\tsreg2, sreg2, 0x0\n'
        if code.count(flag+wait) != 1:
            raise ValueError('unexpected compact flag load')
        code = code.replace(flag+wait, flag.replace('sreg2,', 'sreg29,') + guard
                            + _emit(['s.wait sldcnt(0)', 's.cmp.ne.i32 sreg2, sreg29, 0x0']))

        end = code.index(target + ':')
        code = (code[:end] + '\ts.cbr\t' + target + '\n' + label + ':\n'
                + _compact_grid(base, target) + code[end:])
    return code


def _explicit(pages, name, end, stripe=3, groups=3, cap=624):
    """Persistent independent pages for aligned fallback. One CTA wave at most."""
    # s17 is the persistent warp count. s18 strides over (page, Q residue).
    # All aligned launches have a multiple of 64 pages. The wave
    # limit is divisible by 4, 8 and 16 (warp counts used by these CTAs).
    # v64:95 hold exact E4M3 mantissas, v96:127 the K32 factors,
    # v128:175 the Q panel and its scales, v176:207 the projection
    # scratch / K32 dot outputs and v208:215 the FP32 accumulation.
    outer, inner = name + '_410', name + '_411'
    if not 16 <= cap <= 624 or cap % 16 or not 0 <= stripe <= 6 or not 1 <= groups <= 6:
        raise ValueError('unsafe explicit-scale geometry')
    vec = _vec
    ops = ['v.mov.alllane.b32 vreg1, 0x0', 'v.mov.alllane.b32 vreg2, 0x0']
    if not pages:
        ops += ['s.mov.b32 sreg16, sreg14']
    ops += [
        's.and.b32 sreg2, sreg36, 0xfe0', 's.shrl.b32 sreg2, sreg2, 0x5',
        's.mull.i32 sreg3, sreg32, sreg39', 's.add.i32 sreg3, sreg3, sreg38',
        's.mull.i32 sreg18, sreg3, sreg2',
        f's.cmp.ge.i32 sreg4, sreg18, {hex(cap)}', 's.cbr.nz sreg4, ' + end,
        's.mull.i32 sreg17, sreg2, sreg32', 's.mull.i32 sreg17, sreg17, sreg33',
        f's.min.i32 sreg17, sreg17, {hex(cap)}',
        'v.tid.init vreg8, sreg[36:37]', 'v.shrl.b32 vreg3, vreg8, 0x5',
        'v.mov.v2s sreg2, vreg3, 0x20', 's.add.i32 sreg18, sreg18, sreg2',
        'v.and.b32 vreg8, vreg8, 0x1f', 'v.shrl.b32 vreg6, vreg8, 0x2',
        'v.or.b32 vreg7, vreg6, 0x8', 'v.and.b32 vreg9, vreg8, 0x3',
        's.shrl.b32 sreg29, sreg16, 0x4',
        f's.shll.b32 sreg19, sreg29, {hex(groups)}',
        's.cmp.ge.i32 sreg2, sreg18, sreg19', 's.cbr.nz sreg2, ' + end,
        'v.shrl.b32 vreg10, vreg8, 0x3', 'v.and.b32 vreg11, vreg8, 0x4',
        'v.cmp.eq.i32 sreg2, vreg9, vreg10', 's.mov.b32 sreg3, 0x2',
        'v.shll.b32 vreg10, sreg3, vreg11', 'v.csel.b32 vreg10, vreg10, 0x0, sreg2',
        'v.shll.b32 vreg11, vreg10, 0x8', 'v.shll.b32 vreg12, vreg10, 0x10',
        'v.shll.b32 vreg13, vreg10, 0x18',
        'v.mov.b32 vreg56, 0x7f7f7f7f', 'v.mov.b32 vreg57, 0x7f7f7f7f',
        'v.mov.b32 vreg58, 0x400000',
    ]
    for j in range(4):
        a = 10 + 2*(j % 2)
        for i, v in enumerate((a, 0, a+1, 0) if j<2 else (0, a, 0, a+1)):
            r = 16 + 4*j + i
            ops.append(f'v.madl.i32 vreg{r}, c0x1, vreg{v}, c0x0' if v else f'v.mov.b32 vreg{r}, 0x0')
    ops += ['s.shll.b32 sreg28, sreg16, 0x3',
            's.mov.b32 sreg30, 0xff00ff', 'v.cmp.eq.i32 sreg31, vreg9, 0x0']
    if not pages:
        # The lane owns four columns. Its low column offset and row
        # within an eight-row stripe are independent of the K page.
        ops += ['s.shll.b32 sreg30, sreg16, 0x4',
                'v.shll.b32 vreg59, vreg6, 0x5',
                'v.and.b32 vreg60, vreg9, 0x1',
                'v.shll.b32 vreg60, vreg60, 0x2',
                'v.or.b32 vreg59, vreg59, vreg60',
                'v.and.b32 vreg60, vreg9, 0x2',
                'v.shll.b32 vreg60, vreg60, 0x7',
                'v.or.b32 vreg59, vreg59, vreg60']
    head = _emit(ops) + outer + ':\n'
    ops = [
        f's.shrl.b32 sreg20, sreg18, {hex(groups)}',
        f's.and.b32 sreg20, sreg20, {hex(0x10000-(1<<stripe))}',
        f's.and.b32 sreg2, sreg18, {hex((1<<stripe)-1)}',
        's.or.b32 sreg20, sreg20, sreg2',
        f's.bfe.b32 sreg21, sreg18, {hex((groups<<8)+stripe)}',
        's.mulw.i64.i32 sreg[22:23], sreg20, 0x880',
        's.add.i64 sreg[22:23], sreg[8:9], sreg[22:23]',
        's.add.i64 sreg[24:25], sreg[22:23], 0x800',
    ]
    for f in range(4):
        ops += [f'vmem.ld.b32x4.kp1 {vec(32+4*f)}, [{hex(f*512)} + vreg8 * 0x10] @sreg[22:23]',
                f'vmem.ld.b32x2.kp1 {vec(48+2*f,2)}, [{hex(f*32)} + vreg9 * 0x8] @sreg[24:25]']

    if not pages:
        # Round the causal start down to a whole residue group. At 4K
        # the first half of Q is handled by the direct-ID path.
        ops += [
            's.shll.b32 sreg26, sreg20, 0x2', 's.add.i32 sreg26, sreg26, 0x100',
            's.shrl.b32 sreg27, sreg16, 0x2', 's.add.i32 sreg26, sreg26, !sreg27',
            's.cmp.eq.i32 scc, sreg16, 0x400', 's.mov.b32 sreg27, 0x80',
            's.mov.b32 sreg2, 0x0', 's.csel.b32 sreg27, sreg27, sreg2',
            's.max.i32 sreg26, sreg26, sreg27',
            f's.and.b32 sreg26, sreg26, {hex(256-(1<<groups))}',
            's.or.b32 sreg21, sreg21, sreg26',
        ]

    def loads(panel=21):
        a = [f's.mulw.i64.i32 sreg[22:23], sreg{panel}, 0x1200',
             's.add.i64 sreg[22:23], sreg[6:7], sreg[22:23]',
             's.add.i64 sreg[24:25], sreg[22:23], 0x1000']
        for g in range(8):
            a.append(f'vmem.ld.b32x4.kp1 {vec(128+4*g)}, [{hex(_DISP[g])} + vreg8 * 0x10] @sreg[22:23]')
            for y in (0,1):
                a.append(f'vmem.ld.b32.kp1 vreg{160+2*g+y}, [{hex(64*g)} + vreg{6+y} * 0x4] @sreg[24:25]')
        return a

    init = loads()
    # Prepare the Q addresses while waiting for packed K and exponents.
    ops += init[:3] + ['s.wait vldcnt(0)'] + init[3:]
    for f in range(4):
        for j in range(4):
            ops.append(f'v.mm.mx.f32.f4.m16n16k64.ap0.bp0.bs0 {vec(176+8*j,8)}, '
                       f'{vec(32+4*f)}, {vec(16+4*j)}, vreg[56:57]')
        # Each pair contains eight UE8M0 scales, including exponent zero.
        for i in range(8):
            word = 48+2*f+(i%2)
            shift = 8*(((i//2)%2)*2+i//4)
            r = 96+8*f+i
            ops.append(f'v.bfe.b32 vreg{r}, vreg{word}, {hex(shift)}, 0x8')
        for y in (0,1):
            for upper in (1,0):
                for j in (0,2,1,3):
                    src = 176+16*y+8*(j%2)+2*(j//2)+4*upper
                    dst = 64+8*f+4*y+j
                    old = 'c0x0' if upper else f'vreg{dst}'
                    ops.append(f'v.pcnvt.e4m3x2.f32x2.rtte vreg{dst}, vreg{src}, vreg{src+1}, {old}')
        for r in range(96+8*f,104+8*f):
            ops.append(f'v.shll.b32 vreg{r}, vreg{r}, 0x17')
        for r in range(96+8*f,104+8*f):
            ops.append(f'v.max.u32 vreg{r}, vreg{r}, vreg58')

    # Precompute the column components once per page.
    if pages:
        ops += ['s.and.b32 sreg26, sreg20, 0xfffc', 's.shll.b32 sreg26, sreg26, 0x2',
                's.and.b32 sreg27, sreg20, 0x3', 's.or.b32 sreg26, sreg26, sreg27',
                'v.and.b32 vreg60, vreg6, 0x3', 'v.shll.b32 vreg60, vreg60, 0x2',
                'v.add.i32 vreg60, sreg26, vreg60', 'v.mov.b32 vreg61, sreg20',
                'v.and.b32 vreg62, vreg6, 0xfffc', 'v.or.b32 vreg63, vreg62, 0x8']
    else:
        ops += ['s.and.b32 sreg26, sreg20, 0xfffc',
                's.shll.b32 sreg26, sreg26, 0x7',
                's.and.b32 sreg27, sreg20, 0x3',
                's.shll.b32 sreg27, sreg27, 0x3',
                's.or.b32 sreg26, sreg26, sreg27',
                'v.or.b32 vreg60, sreg26, vreg59']

    head += _emit(ops) + inner + ':\n'
    row_base = 's.shll.b32 sreg26, sreg21, 0x4' if pages else 's.mull.i32 sreg26, sreg21, sreg30'
    ops = [row_base,
           f's.add.i32 sreg21, sreg21, {hex(1<<groups)}',
           's.cmp.lt.i32 sreg27, sreg21, 0x100',
           's.and.b32 sreg2, sreg21, 0xff']
    nxt = loads(2)
    ops += nxt[:3]
    # Four independent MMA fragments fit in v176:207. Scale the oldest
    # only after issuing three younger dots. For each consumed group
    # replace the Q fragment and its two row scales (three loads).
    # At step g, 21 - 3*min(g,3) younger loads may still be in flight.
    lead = 3
    for step in range(8 + lead):
        if step < 8:
            t = 176 + 8*(step % 4)
            wait = 21 - 3*min(step, lead)
            ops.append(f's.wait vldcnt({wait})')
            ops.append(f'v.mm.f32.f8.e4m3.e4m3.m16n16k32 {vec(t,8)}, '
                       f'{vec(128+4*step)}, {vec(64+4*step)}')
        if step < lead:
            continue
        # Retire in increasing K32 order, preserving the FP32 FMA chain.
        g = step - lead
        t = 176 + 8*(g % 4)
        ops.append(nxt[3+3*g])
        for z in range(8):
            x = 160+2*g+z//2%2
            ops.append(f'v.mul.f32 vreg{t+z}, vreg{t+z}, vreg{x}')
        ops.extend(nxt[4+3*g:6+3*g])
        for z in range(8):
            r = 208+z
            prev = f'vreg{r}' if g else 'c0x0'
            ops.append(f'v.fma.f32.rtte vreg{r}, vreg{t+z}, vreg{96+4*g+2*(z//4)+z%2}, {prev}')

    for y in (0,1):
        for i in (0,1):
            src = 208+2*y+4*i
            ops.append(f'v.byte.prmt.b32 vreg{216+2*y+i}, vreg{src}, vreg{src+1}, 0x7632')
    if not pages:
        ops += ['v.add.i32 vreg220, sreg26, vreg60',
                'v.add.i32 vreg221, sreg28, vreg220',
                'vmem.st.b32x2 vreg[216:217], [0x0 + vreg220 * 0x2] @sreg[10:11]',
                'vmem.st.b32x2 vreg[218:219], [0x0 + vreg221 * 0x2] @sreg[10:11]']
    else:
        for y in (0,1):
            i = 216+2*y
            ops += [f'v.max.i16x2 vreg220, vreg{i}, vreg{i+1}',
                    f'v.or.b32 vreg222, sreg26, vreg{62+y}',
                    f'v.or.b32 vreg223, sreg26, vreg{6+y}',
                    'v.madl.i32 vreg222, sreg29, vreg222, vreg60',
                    'v.madl.i32 vreg223, sreg29, vreg223, vreg61',
                    'v.shll.b32 vreg222, vreg222, 0x2',
                    'v.or.b32 vreg222, vreg222, vreg9',
                    'v.shuffle.bfly.b32 vreg221, vreg220, 0x1, 0x3e0',
                    'v.max.i16x2 vreg220, vreg220, vreg221',
                    'v.shuffle.bfly.b32 vreg221, vreg220, 0x2, 0x3e0',
                    'v.max.i16x2 vreg220, vreg220, vreg221',
                    'v.byte.prmt.b32 vreg221, vreg220, vreg220, 0x1032',
                    'v.max.i16x2 vreg220, vreg220, vreg221',
                    'v.add.i16x2 vreg221, !sreg30, vreg220',
                    _DELTA_ON,
                    f'v.add.i16x2 vreg{i}, !vreg221, vreg{i}',
                    f'v.add.i16x2 vreg{i+1}, !vreg221, vreg{i+1}',
                    _DELTA_OFF,
                    f'v.byte.prmt.b32 vreg{i}, vreg{i}, vreg{i+1}, 0x6420',
                    f'vmem.st.b32.sign vreg{i}, [0x0 + vreg222 * 0x4] @sreg[10:11]']
            # Peak pointers for the two rows differ by eight rows.
            ops += ['s.lop.emsk sreg2, sreg31 # 0x8',
                    's.cbr.az emsk, ' + name + '_42'+str(y),
                    'vmem.st.b16.sign vreg220, [0x0 + vreg223 * 0x2] @sreg[12:13]']
            head += _emit(ops) + name + '_42'+str(y)+':\n'
            ops = ['s.or.b32 emsk, emsk, sreg2']
    ops += ['s.cbr.nz sreg27, ' + inner, 's.wait vldcnt(0)',
            's.add.i32 sreg18, sreg18, sreg17', 's.cmp.lt.i32 sreg2, sreg18, sreg19',
            's.cbr.nz sreg2, ' + outer, 's.wait pipe_flush']
    return head + _emit(ops)



def _attach(kernel, pages=False, compact=False):
    # Branch on the uniform flag before any empty-warp exit. Ordinary
    # long grids retain the compiler branch in s2.
    flag = 29 if compact or not pages else 2
    guard = re.search(rf'\ts.cbr.nz\tsreg{flag}, (BB\d+_\d+)', kernel)
    target = guard[1]
    base = target.rsplit('_', 1)[0]
    label = base + '_300'
    body = _explicit(pages, base, target, stripe=3 if pages else 2)
    if compact:
        # Only a negative split word enters the short grid. Restore the
        # peak pointer saved by _raw_head before the explicit-scale loop.
        body = _emit(['s.mov.b32 sreg12, sreg30', 's.mov.b32 sreg13, sreg31']) + body
    elif pages:
        # The split word carries bit 24 only for aligned 4096-row appends.
        # All other grids retain the separately launched scale handler.
        body = _emit(['s.and.b32 sreg2, sreg15, 0x1000000',
                      's.cmp.eq.i32 sreg2, sreg2, 0x0', 's.cbr.nz sreg2, ' + target]) + body
    end = kernel.index('\tsimt.exit')
    return (kernel[:guard.start(1)] + label + kernel[guard.end(1):end]
            + '\tsimt.exit\n' + label + ':\n' + body + kernel[end:])



# The first histogram of aligned 8K..48K rows. These hashes cover the
# whole kernel, including its register ABI, for the device-only and JIT
# builds. The second field is the first
# free vector register up to the block barrier after the histogram.
_ROW_HIST = {
    2: (('e02905cf49ef97b81f5881586df02d911a809c7f44e343eed33f144f4797b495',), 34),
    3: (('9912998d12da463f8161e8f126b370099cd4a18c2ee824f4144d4f4b4916b5df',), 32),
    4: (('c011c4ec5fe32172c2973f5384a682e3663ce1c4a29e8d5d210f466002f3e8bc',), 30),
    5: (('2a7ade20fd9075bbbdd87a1b654ea2ce585b914b87b570e47f805a2bb885d3a2',), 30),
    6: (('017d3ab211380e821e830a3164ec2c95cc83065e429838943056cede5fae8a56',), 28),
    7: (('1783bc6a8207240bef4a658a28a56221f675818e6c8a3f172f7e4ce0bcee4add',), 26),
    8: (('94167276b7633a21de5ee5a16fc4084f1d0bb06d512d708fc9ffbebfb20f2042',), 28),
    9: (('67f190159de3c0a879cb1f2f73ad5e506e8417759173cd659e8b1f3439bdcc07',), 28),
    10: (('92b9eeff43fad74beb6df76dd0558fa62e857f2bf869c3afc226634dd2091528',), 28),
    11: (('9c4e92555f362c5f2a4d5349dd85459f83ccafb72169ae2e8b391a02ee79d100',), 28),
    12: (('61866760ff3ace405634ca6be46aef78f28bb0fa8bd528723a3fe6a93fc2e9ad',), 28),
}


def _masked_histogram(kernel, sym, items, threads):
    # Keep the compiler's exact CUDA path for any unreviewed codegen.
    expected, v = _ROW_HIST.get(items * threads // 1024, ((), None))
    if not expected or _digest(kernel, sym) not in expected:
        return kernel
    lines = kernel.splitlines()
    first = next(i for i, x in enumerate(lines) if 'tsm.atm.add' in x) - 9
    end = next(i for i in range(first, len(lines)) if 's.wait\ttsmcnt(0)' in lines[i])
    # All lanes enter here after the pilot barrier. s52 saves the active
    # lanes. s53..56 and v..v+7 are dead on entry and before the next use.
    # In this region only the packed subtract needs saturation. Scalar
    # indexing in the causal tail cannot overflow. Restore SAT before sync.
    ops = [f'v.mov.b32 vreg{v+7}, 0x1', 's.ibfi.b32 mode, 0x10107',
           's.mov.b32 sreg52, emsk', f'v.mov.b32 vreg{v}, 0x81000000']
    pairs = []

    def issue():
        if not pairs:
            return
        # Issue two pairs together. 0x80xx is the entire voting range.
        # Sign-compare before extracting either byte, with no divergent
        # branch and no atomic for inactive keys. The non-returning TSM
        # operation leaves the increment register available for reuse.
        for j, source in enumerate(pairs):
            ops.append(f'v.add.i16x2 vreg{v+1+j}, {source}')
        for j in range(len(pairs)):
            ops.append(f'v.cmp.lt.i16 sreg{53+2*j}, vreg{v+1+j}, 0x8100')
            ops.append(f'v.cmp.lt.i32 sreg{54+2*j}, vreg{v+1+j}, vreg{v}')
        for j in range(len(pairs)):
            ops.append(f'v.cnvt.u32.u8 vreg{v+3+2*j}, vreg{v+1+j}')
            ops.append(f'v.bfe.b32 vreg{v+4+2*j}, vreg{v+1+j}, 0x10, 0x8')
        for j in range(2*len(pairs)):
            ops.append(f's.mov.b32 emsk, sreg{53+j}')
            ops.append(f'tsm.atm.add.u32 vreg{v+7}, [0x0 + vreg{v+3+j} * 0x4]')
        ops.append('s.mov.b32 emsk, sreg52')
        pairs.clear()

    i, count = first, 0
    while i < end:
        if '0x10107' in lines[i]:
            # The matched compiler block is two conditional increments.
            # Reuse its operand registers, including the causal tail masks.
            block = lines[i:i+23]
            if ('v.add.i16x2' not in block[1] or 's.or.b32' not in block[-1]
                    or sum('tsm.atm.add' in x for x in block) != 2):
                return kernel
            pairs.append(block[1].split(', ', 1)[1])
            count += 2
            if len(pairs) == 2:
                issue()
            i += len(block)
        else:
            # Delaying a subtract past a tighter load wait is safe. Flush
            # the pending pair before any tail register is used again.
            if 'vldcnt' not in lines[i]:
                issue()
            ops.append(lines[i].strip())
            i += 1
    issue()
    if count != items:
        return kernel
    ops.append('s.ibfi.b32 mode, 0x107')
    scheduled = '\n'.join(lines[:first] + ['\t'+x for x in ops] + lines[end:]) + '\n'
    return _winner_stores(scheduled, items, threads)


def _winner_stores(kernel, items, threads):
    """Only used after the whole selector's register allocation has been verified."""
    # Keep the compiler's reservation and its outer reconvergence. The work
    # per lane is bounded by the number of keys it examined. Remove one bit
    # and advance the store's displacement by four bytes at each step.
    vote = kernel.index('tsm.atm.add.u32.rtn', kernel.rindex('s.blksyn'))
    # The SDK may insert loop-depth comments after the label. Ignore
    # comment-only lines just as _digest does, never skip an instruction.
    entry = re.search(r'^(BB\d+_\d+):[ \t]*(?:;[^\n]*)?\n'
                      r'(?:[ \t]*(?:;[^\n]*)?\n)*[ \t]+v\.blzd\.b32\s', kernel[vote:], re.M)
    if not entry:
        return kernel
    start = vote + entry.start()
    end = kernel.index('simt.rcbr.t', start)
    label = entry[1] + '_stores_done'
    # v38..42 and s52..57 are dead at this point. The accumulated mask
    # for ties may still need the original winning mask in every CTA.
    mask, base, pos = (8, 7, 6)
    code = [f's.mov.b32 sreg52, {hex(2*threads)}',
            f's.mov.b32 sreg53, {hex((-32*threads-1) & 65535)}',
            's.mov.b32 sreg54, 0x80000000', 's.mov.b32 sreg55, emsk']
    for j in range(items):
        # bit = clz(mask). The two MADs reproduce the CUDA halfword
        # correction. Even at 384 threads the intermediate fits in i16.
        code.extend([f'v.blzd.b32 vreg39, vreg{mask}',
                     'v.shrl.b32 vreg41, sreg54, vreg39',
                     f'v.xor.b32 vreg{mask}, vreg41, vreg{mask}',
                     'v.shrl.b32 vreg40, vreg39, 0x4',
                     f'v.madw.u32.u16 vreg38, sreg52, vreg39, vreg{base}',
                     f'v.cmp.ne.i32 sreg56, vreg{mask}, 0x0',
                     'v.madw.i32.i16 vreg42, sreg53, vreg40, vreg38'])
        if j == 0:
            code.append('s.wait tsmcnt(0)')
        code.extend([f'vmem.st.b32 vreg42, [{hex(4*j)} + vreg{pos} * 0x4] @sreg[10:11]',
                     's.lop.emsk sreg57, sreg56 # 0x8',
                     f's.cbr.az emsk, {label}'])
    return (kernel[:start] + _emit(code) + label + ':\n'
            + '\ts.mov.b32 emsk, sreg55\n\t' + kernel[end:])


def schedule(text):
    """Transform only the entry selected by the host, checking its complete register ABI."""
    kernels = re.findall(r'^\.kernel (\S+)$', text, re.M)
    if len(kernels) != 1:
        raise ValueError("expected one MoBA kernel")
    sym, = kernels
    start = text.index('.kernel ' + sym)
    end = text.index('; -- End function', start)
    if '7compact6mediumI' in sym:
        match = re.search(r'6mediumILi(\d+)ELi(\d+)ELb1ELb1E', sym)
        if match is None:
            raise ValueError("unknown row histogram")
        kernel = _masked_histogram(text[start:end], sym, int(match[1]), int(match[2]))
    else:
        start = text.rindex('\t.section\t.hg_info.' + sym, 0, start)
        kernel = text[start:end]
        vector = re.search(r'15vector_interiorILi(\d+)ELi232ELi4ELi3ELi1EE', sym)
        if vector:
            reuse = int(vector[1])
            kernel = _rewrite(kernel, sym, (reuse, 3))
            if reuse in (32, 64, 128, 256):
                kernel = _attach(kernel, pages=True, compact=reuse == 32)
        elif '8raw_rowsILi0ELi232ELi1ELb1ELi1ELb0EE' in sym:
            kernel = _attach(_raw(kernel, sym))
        elif '7compact11shared_rowsI' in sym:
            kernel = _attach(_shared(kernel, sym))
        else:
            raise ValueError("unknown row specialization")
    return text[:start] + kernel + text[end:]


def _assembler_flags(cc, cache):
    """Return flags for the optional assembler pass. DeepGEMM owns the JIT cache."""
    compiler = Path(cc).resolve()
    assembler = compiler.with_name("hgas")
    if not assembler.is_file():
        assembler = compiler.parents[2] / "bin" / "hgas"
    if not assembler.is_file():
        return ""
    script = Path(__file__).resolve()
    command = shlex.join([sys.executable, "-I", str(script), str(assembler)])
    digest = hashlib.sha256(script.read_bytes() + command.encode())
    for tool in compiler, assembler:
        stat = tool.stat()
        digest.update(repr((str(tool), stat.st_size, stat.st_mtime_ns)).encode())
    root = Path(cache).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    wrapper = root / ("moba-hgas-" + digest.hexdigest())
    if not wrapper.exists():
        with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
            f.write('#!/bin/sh\nexec ' + command + ' "$@"\n')
        os.chmod(f.name, 0o700)
        os.replace(f.name, wrapper)
    return " -DDG_MOBA_SCHEDULE -fas-with-hgas --hgas-path=" + shlex.quote(str(wrapper))


def configure(cc, cache):
    try:
        return _assembler_flags(cc, cache)
    except OSError:
        return ""


if __name__ == "__main__":
    assembler, *args = sys.argv[1:]
    path = Path(args[args.index('--isa=15') + 1])
    path.write_text(schedule(path.read_text()))
    subprocess.run([assembler, *args], check=True)
