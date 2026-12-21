"""Compare four stream_suite.py reports in serial, paired, paired, serial order."""
import argparse
import json
import statistics
from pathlib import Path
import runpy

check_baseline = runpy.run_path(str(Path(__file__).with_name('stream_suite.py')))['check_baseline']


def compare(arms):
    if [a['streams'] for a in arms] != [1, 2, 2, 1]:
        raise ValueError('expected one, two, two, one streams')
    ref = arms[0]
    for a in arms:
        if any(a[k] != ref[k] for k in ('model', 'case_inputs', 'runs')):
            raise ValueError('incompatible reports')
        if a['aggregate_wall_s'] <= 0:
            raise ValueError('invalid duration')
        check_baseline(a['rows'], ref['rows'])
        expected = {(name, i) for name in a['case_inputs'] for i in range(a['runs'])}
        if not expected or {(r['case'], r['run']) for r in a['rows']} != expected:
            raise ValueError('incomplete report')
        for r in a['rows']:
            if r['input_sha256'] != a['case_inputs'][r['case']] or r['streams'] != a['streams']:
                raise ValueError('wrong prompt or concurrency')
    def summarize(x, y):
        rows = x['rows'] + y['rows']
        seconds = x['aggregate_wall_s'] + y['aggregate_wall_s']
        visible = [r['first_visible_s'] for r in rows if r['first_visible_s'] is not None]
        return dict(streams=x['streams'], requests=len(rows),
                    complete=sum(r['finish']=='stop' for r in rows),
                    visible=len(visible),
                    first_visible_median_s=statistics.median(visible) if visible else None,
                    latency_median_s=statistics.median(r['wall_s'] for r in rows),
                    total_tok_s=sum(r['usage']['completion_tokens'] for r in rows)/seconds,
                    visible_chars_s=sum(r['content_chars'] for r in rows)/seconds)
    a, b, c, d = arms
    serial, paired = summarize(a, d), summarize(b, c)
    return dict(serial=serial, paired=paired,
                forward=a['aggregate_wall_s']/b['aggregate_wall_s'],
                reverse=d['aggregate_wall_s']/c['aggregate_wall_s'],
                combined=paired['total_tok_s']/serial['total_tok_s'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', type=Path, nargs=4)
    args = parser.parse_args()
    print(json.dumps(compare([json.loads(p.read_text(encoding='utf8')) for p in args.reports]), indent=2))
