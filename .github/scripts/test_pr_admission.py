"""Offline regression tests for the privileged admission publisher."""
import copy
import unittest
from unittest.mock import patch

import pr_admission as admission


def result(verdict='READY'):
    return {'verdict': verdict,
            'checks': {f'H{i}': {'status': 'PASS', 'evidence': 'report URL / revision'}
                       for i in range(1, 9)},
            'blocking_defects': False, 'summary': 'Checked @owner',
            'required_changes': '', 'owner_notes': ''}


class FakeGitHub:
    repo = 't-head/DeepGEMM-for-sail'

    def __init__(self):
        self.pr = {'number': 42, 'title': 'Feature', 'body': 'Related #289',
                   'head': {'sha': 'a' * 40}, 'base': {'sha': 'b' * 40, 'ref': 'main'},
                   'state': 'open', 'draft': False}
        self.comments = []
        self.reviews = []
        self.inline = []
        self.issue = {'title': 'Requirements', 'body': 'Acceptance', 'state': 'open'}
        self.issue_comments = []
        self.labels = set()
        self.writes = []
        self.change_after_label = False

    def api(self, path, method='GET', data=None):
        if method != 'GET':
            self.writes.append((path, method, data))
        if path == 'pulls/42':
            return copy.deepcopy(self.pr)
        if path == 'issues/289':
            return copy.deepcopy(self.issue)
        if path == '':
            return {'default_branch': 'main'}
        if path == 'labels/' + admission.LABEL:
            return {'name': admission.LABEL}
        if path == 'issues/42/comments' and method == 'POST':
            self.comments.append({'id': 1, 'user': {'login': 'github-actions[bot]'}, **data})
            return
        if path == 'issues/comments/1' and method == 'PATCH':
            self.comments[0].update(data)
            return
        if path == 'issues/42/labels' and method == 'POST':
            self.labels.update(data['labels'])
            if self.change_after_label:
                self.pr['head']['sha'] = 'c' * 40
            return
        if path.startswith('actions/workflows/'):
            return
        raise AssertionError((path, method))

    def pages(self, path):
        return copy.deepcopy({'issues/42/comments': self.comments,
                              'pulls/42/reviews': self.reviews,
                              'pulls/42/comments': self.inline,
                              'issues/289/comments': self.issue_comments}[path])

    def remove_label(self, number):
        self.labels.discard(admission.LABEL)
        self.writes.append(('remove', number))


class AdmissionTest(unittest.TestCase):
    def setUp(self):
        self.gh = FakeGitHub()
        self.snapshot = admission.snapshot(self.gh, 42)

    def publish(self, value=None):
        return admission.publish(self.gh, self.snapshot, value or result(), 'https://run')

    def test_ready_publishes_and_labels(self):
        self.assertTrue(self.publish())
        self.assertIn(admission.LABEL, self.gh.labels)
        self.assertIn('admission-snapshot:', self.gh.comments[0]['body'])
        self.assertNotIn('@owner', self.gh.comments[0]['body'])

    def test_nonready_removes_existing_label(self):
        for verdict in ('NEEDS_UPDATE', 'NEEDS_MAINTAINER'):
            self.gh.labels.add(admission.LABEL)
            self.publish(result(verdict))
            self.assertNotIn(admission.LABEL, self.gh.labels)

    def test_reuses_own_comment_without_changing_snapshot(self):
        self.publish()
        self.assertEqual(admission.snapshot(self.gh, 42), self.snapshot)
        self.publish()
        self.assertEqual(len(self.gh.comments), 1)

    def test_new_commit_does_not_publish_old_result(self):
        self.gh.pr['head']['sha'] = 'c' * 40
        self.assertFalse(self.publish())
        self.assertEqual(self.gh.writes, [])

    def test_changed_evidence_does_not_publish(self):
        changes = [lambda: self.gh.pr.update(body='Changed requirements'),
                   lambda: self.gh.issue.update(body='Changed acceptance'),
                   lambda: self.gh.comments.append({'body': 'New report'}),
                   lambda: self.gh.inline.append({'body': 'Bug found'}),
                   lambda: self.gh.reviews.append({'body': 'Review changed'})]
        for change in changes:
            with self.subTest(change=change):
                self.setUp()
                change()
                self.assertFalse(self.publish())
                self.assertEqual(self.gh.writes, [])

    def test_spoofed_summary_is_not_excluded(self):
        self.gh.comments.append({'user': {'login': 'contributor'}, 'body': admission.MARKER})
        self.assertNotEqual(self.snapshot, admission.snapshot(self.gh, 42))

    def test_push_during_label_write_revokes_label(self):
        self.gh.change_after_label = True
        self.assertFalse(self.publish())
        self.assertNotIn(admission.LABEL, self.gh.labels)

    def test_closed_and_draft_pr_never_label(self):
        for change in ({'state': 'closed'}, {'draft': True}):
            self.setUp()
            self.gh.pr.update(change)
            self.snapshot = admission.snapshot(self.gh, 42)
            self.assertFalse(self.publish())
            self.assertNotIn(admission.LABEL, self.gh.labels)

    def test_incomplete_or_contradictory_result_rejected(self):
        for status in ('FAIL', 'UNKNOWN', 'bogus'):
            value = result()
            value['checks']['H5']['status'] = status
            with self.assertRaises(ValueError):
                self.publish(value)
        for mutation in [lambda r: r['checks'].pop('H1'),
                         lambda r: r.update(blocking_defects=True),
                         lambda r: r['checks']['H1'].update(evidence='')]:
            value = result()
            mutation(value)
            with self.assertRaises(ValueError):
                self.publish(value)
        self.assertEqual(self.gh.writes, [])

    def test_reasoned_na_allowed(self):
        value = result()
        value['checks']['H5'] = {'status': 'N/A', 'evidence': 'No kernel changes'}
        self.assertTrue(self.publish(value))

    def test_dispatch_uses_only_main_and_pr_number(self):
        admission.dispatch(self.gh, 42)
        self.assertEqual(self.gh.writes[-1][2],
                         {'ref': 'main', 'inputs': {'pr_number': '42',
                                                  'snapshot': admission.json.dumps(self.snapshot)}})

    def test_closed_event_only_invalidates(self):
        self.gh.labels.add(admission.LABEL)
        self.gh.pr['state'] = 'closed'
        admission.dispatch(self.gh, 42)
        self.assertNotIn(admission.LABEL, self.gh.labels)
        self.assertEqual(len(self.gh.writes), 1)

    def test_bot_comments_do_not_trigger_feedback_loop(self):
        admission.route(self.gh, {'issue': {'number': 42, 'pull_request': {'url': 'url'}},
                                 'comment': {'user': {'type': 'Bot'}}})
        self.assertEqual(self.gh.writes, [])

    def test_repository_root_url_has_no_trailing_slash(self):
        with patch.dict(admission.os.environ, {'GITHUB_REPOSITORY': self.gh.repo,
                                               'GH_TOKEN': 'test-only'}):
            with patch.object(admission, 'urlopen') as open_url:
                open_url.return_value.__enter__.return_value.read.return_value = b'{}'
                admission.GitHub().api('')
                self.assertEqual(open_url.call_args.args[0].full_url,
                                 'https://api.github.com/repos/' + self.gh.repo)

    def test_pagination_preserves_query(self):
        with patch.dict(admission.os.environ, {'GITHUB_REPOSITORY': self.gh.repo}):
            gh = admission.GitHub()
        with patch.object(gh, 'api', side_effect=[[{}] * 100, []]) as api:
            self.assertEqual(len(gh.pages('issues?state=all')), 100)
            self.assertEqual(api.call_args.args[0], 'issues?state=all&per_page=100&page=2')

    def test_ready_cannot_also_require_changes(self):
        value = result()
        value['required_changes'] = 'Must supply regression report'
        with self.assertRaises(ValueError):
            self.publish(value)

    def test_human_report_comment_rechecks(self):
        admission.route(self.gh, {'issue': {'number': 42, 'pull_request': {'url': 'url'}},
                                 'comment': {'user': {'type': 'User'}}})
        self.assertEqual(self.gh.writes[-1][1], 'POST')

    def test_reconcile_missing_or_changed_record(self):
        original_pages = self.gh.pages
        def pages(path):
            if path.startswith('issues?'):
                return [{'number': 42, 'pull_request': {'url': 'url'},
                         'labels': [{'name': admission.LABEL}]}]
            return original_pages(path)
        with patch.object(self.gh, 'pages', side_effect=pages):
            with patch.dict(admission.os.environ, {'GITHUB_EVENT_NAME': 'schedule'}):
                admission.route(self.gh, {})
        self.assertEqual(self.gh.writes[-1][1], 'POST')

    def test_reconcile_current_ready_is_quiet(self):
        self.publish()
        self.gh.writes.clear()
        original_pages = self.gh.pages
        def pages(path):
            if path.startswith('issues?'):
                return [{'number': 42, 'pull_request': {'url': 'url'},
                         'labels': [{'name': admission.LABEL}]}]
            return original_pages(path)
        with patch.object(self.gh, 'pages', side_effect=pages):
            with patch.dict(admission.os.environ, {'GITHUB_EVENT_NAME': 'schedule'}):
                admission.route(self.gh, {})
        self.assertEqual(self.gh.writes, [])

    def test_api_failure_does_not_label(self):
        with patch.object(self.gh, 'pages', side_effect=RuntimeError('API unavailable')):
            with self.assertRaises(RuntimeError):
                self.publish()
        self.assertEqual(self.gh.writes, [])


if __name__ == '__main__':
    unittest.main()
