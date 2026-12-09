"""Trusted PR admission controller. Never imports or executes PR-head code."""
import hashlib
import json
import os
import re
import sys
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

LABEL = 'ready-for-owner-review'
MARKER = '<!-- deepgemm-pr-admission:automation:v1 -->'
WORKFLOW = 'pr-admission.lock.yml'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class GitHub:
    def __init__(self):
        self.repo = os.environ['GITHUB_REPOSITORY']
        self.root = os.environ.get('GITHUB_API_URL', 'https://api.github.com')

    def api(self, path, method='GET', data=None):
        request = Request(self.root + '/repos/' + self.repo + ('/' + path if path else ''),
                          data=None if data is None else json.dumps(data).encode(),
                          method=method, headers={
                              'Authorization': 'Bearer ' + os.environ['GH_TOKEN'],
                              'Accept': 'application/vnd.github+json',
                              'Content-Type': 'application/json',
                              'X-GitHub-Api-Version': '2022-11-28',
                          })
        with urlopen(request, timeout=60) as response:
            body = response.read()
            return json.loads(body) if body else None

    def pages(self, path):
        results = []
        for page in range(1, 101):
            items = self.api(f'{path}{"&" if "?" in path else "?"}per_page=100&page={page}')
            results.extend(items)
            if len(items) < 100:
                return results
        raise ValueError('Evidence pagination limit exceeded; cannot claim complete review')

    def remove_label(self, number):
        try:
            self.api(f'issues/{number}/labels/{LABEL}', 'DELETE')
        except HTTPError as error:
            if error.code != 404:
                raise


def own_summary(comment):
    return (comment.get('user', {}).get('login') == 'github-actions[bot]'
            and comment.get('body', '').startswith(MARKER))


def snapshot(gh, number):
    pr = gh.api(f'pulls/{number}')
    comments = gh.pages(f'issues/{number}/comments')
    reviews = gh.pages(f'pulls/{number}/reviews')
    inline = gh.pages(f'pulls/{number}/comments')
    # Same-repository issue references in the PR body are tracked as mutable evidence.
    body = pr.get('body') or ''
    refs = set(int(x) for x in re.findall(r'(?<![\w/])#(\d+)\b', body))
    refs.update(int(x) for x in re.findall(
        re.escape('https://github.com/' + gh.repo + '/issues/') + r'(\d+)\b', body))
    if len(refs) > 30:
        raise ValueError('Too many linked issues; requires maintainer review')
    issues = []
    for ref in sorted(refs - {number}):
        issue = gh.api(f'issues/{ref}')
        issues.append([ref, issue.get('title'), issue.get('body'), issue.get('state'),
                       gh.pages(f'issues/{ref}/comments')])
    materials = [pr['title'], body,
                 [c for c in comments if not own_summary(c)], reviews, inline, issues]
    # Do not hash PR.updated_at: adding our own label/comment changes it.
    return {'pr': number, 'head': pr['head']['sha'], 'base': pr['base']['sha'],
            'base_ref': pr['base']['ref'], 'state': pr['state'], 'draft': pr['draft'],
            'materials': digest(materials)}


def validate_result(result):
    if not isinstance(result, dict) or result.get('verdict') not in {
            'READY', 'NEEDS_UPDATE', 'NEEDS_MAINTAINER'}:
        raise ValueError('Invalid admission verdict')
    checks = result.get('checks')
    if not isinstance(checks, dict) or set(checks) != {f'H{i}' for i in range(1, 9)}:
        raise ValueError('All H1-H8 checks are required')
    for check in checks.values():
        if (not isinstance(check, dict) or check.get('status') not in
                {'PASS', 'FAIL', 'UNKNOWN', 'N/A'} or
                not isinstance(check.get('evidence'), str) or not check['evidence'].strip()):
            raise ValueError('Each check requires a status and evidence/reason')
    for field in ['summary', 'required_changes', 'owner_notes']:
        if not isinstance(result.get(field), str):
            raise ValueError('Missing text field: ' + field)
    if not isinstance(result.get('blocking_defects'), bool):
        raise ValueError('blocking_defects must be boolean')
    if result['verdict'] == 'READY' and (result['blocking_defects'] or
                                        result['required_changes'].strip() or any(
            c['status'] not in {'PASS', 'N/A'} for c in checks.values())):
        raise ValueError('READY contradicts checklist/blocking defects')
    if len(json.dumps(result)) > 35000:
        raise ValueError('Admission result exceeds size limit')
    return result


def render(result, expected, run_url):
    lines = [MARKER, '### PR 准入检查：' + result['verdict'],
             f"检查提交：`{expected['head']}`；规则 / base：`{expected['base']}`",
             f'执行记录：[GitHub Actions]({run_url})', '', result['summary'], '',
             '| 条款 | 结果 | 证据 / 不适用理由 |', '| --- | --- | --- |']
    for name, check in sorted(result['checks'].items()):
        evidence = check['evidence'].replace('|', '\\|').replace('\n', '<br>')
        lines.append(f"| {name} | {check['status']} | {evidence} |")
    lines.extend(['', '#### 需要补充或修改', result['required_changes'] or '无。',
                  '', '#### Owner 人工关注项', result['owner_notes'] or '无。',
                  '通过准入不代表批准合入；后置 CI 与 Owner review 仍须完成。',
                  '<!-- admission-snapshot:' + json.dumps(expected, sort_keys=True) + ' -->'])
    # Evidence text is not allowed to send incidental mentions/notifications.
    return '\n'.join(lines).replace('@', '@\u200b')


def publish(gh, expected, result, run_url):
    number = expected['pr']
    validate_result(result)
    if snapshot(gh, number) != expected:
        print('Stale admission result; no publication')
        return False
    gh.remove_label(number)
    if expected['state'] != 'open' or expected['draft']:
        return False
    body = render(result, expected, run_url)
    previous = [c for c in gh.pages(f'issues/{number}/comments') if own_summary(c)]
    if previous:
        gh.api(f"issues/comments/{previous[-1]['id']}", 'PATCH', {'body': body})
    else:
        gh.api(f'issues/{number}/comments', 'POST', {'body': body})
    if result['verdict'] == 'READY' and snapshot(gh, number) == expected:
        # Label must be explicitly provisioned; a missing label is setup failure.
        gh.api('labels/' + LABEL)
        gh.api(f'issues/{number}/labels', 'POST', {'labels': [LABEL]})
        if snapshot(gh, number) != expected:
            gh.remove_label(number)
            return False
    return True


def dispatch(gh, number):
    gh.remove_label(number)
    pr = gh.api(f'pulls/{number}')
    if pr['state'] != 'open' or pr['draft'] or pr['base']['ref'] != 'main':
        return
    branch = gh.api('')['default_branch']
    gh.api(f'actions/workflows/{WORKFLOW}/dispatches', 'POST',
           {'ref': branch, 'inputs': {'pr_number': str(number),
                                    'snapshot': json.dumps(snapshot(gh, number))}})


def route(gh, event):
    if 'pull_request' in event:
        dispatch(gh, event['pull_request']['number'])
    elif event.get('issue', {}).get('pull_request'):
        if event.get('comment', {}).get('user', {}).get('type') != 'Bot':
            dispatch(gh, event['issue']['number'])
    elif event.get('inputs', {}).get('pr_number'):
        dispatch(gh, int(event['inputs']['pr_number']))
    elif os.environ.get('GITHUB_EVENT_NAME') == 'schedule':
        # Reconcile labelled PRs only; do not spend model tokens on every open PR.
        for issue in gh.pages('issues?state=all&labels=' + LABEL):
            if not issue.get('pull_request') or not any(
                    label['name'] == LABEL for label in issue.get('labels', [])):
                continue
            number = issue['number']
            current = snapshot(gh, number)
            summaries = [c for c in gh.pages(f'issues/{number}/comments') if own_summary(c)]
            match = re.search(r'<!-- admission-snapshot:(.*?) -->',
                              summaries[-1]['body'] if summaries else '')
            try:
                recorded = json.loads(match[1]) if match else None
            except (ValueError, TypeError):
                recorded = None
            if recorded != current:
                dispatch(gh, number)


def main():
    gh = GitHub()
    mode = sys.argv[1]
    if mode == 'route':
        with open(os.environ['GITHUB_EVENT_PATH']) as file:
            route(gh, json.load(file))
    elif mode == 'prepare':
        number = int(os.environ['PR_NUMBER'])
        if number <= 0:
            raise ValueError('Invalid PR number')
        gh.remove_label(number)
        value = snapshot(gh, number)
        if value['state'] != 'open' or value['draft'] or value['base_ref'] != 'main':
            raise ValueError('PR is not eligible for admission')
        # Fail closed until the policy dependency has landed in the trusted base.
        gh.api('contents/docs/pr-admission.md?ref=' + quote(value['base']))
        if value != json.loads(os.environ['ADMISSION_SNAPSHOT']):
            raise ValueError('Snapshot changed before agent execution; rerun admission')
    elif mode == 'publish':
        with open(os.environ['GH_AW_AGENT_OUTPUT']) as file:
            items = json.load(file)['items']
        results = [item for item in items if item.get('type') == 'publish_admission']
        if len(results) != 1:
            raise ValueError('Exactly one admission result required')
        if os.environ.get('GH_AW_SAFE_OUTPUTS_STAGED') == 'true':
            print('Staged output; no writes')
            return
        run_url = (os.environ['GITHUB_SERVER_URL'] + '/' + gh.repo + '/actions/runs/'
                   + os.environ['GITHUB_RUN_ID'])
        publish(gh, json.loads(os.environ['ADMISSION_SNAPSHOT']),
                json.loads(results[0]['result']), run_url)
    else:
        raise ValueError('Unknown mode')


if __name__ == '__main__':
    main()
