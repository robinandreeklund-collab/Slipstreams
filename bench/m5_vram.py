"""Single-stream Mistral VRAM comparison. Invoked by the locked E2E worker."""
import json
import math
import os
import re
import statistics
from pathlib import Path

TAIL_QUESTIONS = Path(__file__).parent / 'measurements/m5-2026-12-21/codex-longtail/questions.json'


def tail_questions(short, medium=False):
    if medium == 'anchordeep':
        return TAIL_QUESTIONS.with_name('anchor-deep.json')
    if medium == 'anchorchat':
        return TAIL_QUESTIONS.with_name('anchor-chat.json')
    if medium == 'bonusmix':
        return TAIL_QUESTIONS.with_name('bonus-holdout.json')
    if medium:
        return TAIL_QUESTIONS.with_name('medium-answers.json')
    return TAIL_QUESTIONS.with_name('short-answers.json') if short else TAIL_QUESTIONS


def check_fixed_reference(reference, meta):
    prior = json.loads((reference/'manifest.json').read_text())
    if prior['mode'] != 'tailfixed' or prior['sha256'] != meta['sha256'] or prior['gpu'] != meta['gpu']:
        raise ValueError('Fixed comparison needs identical binaries, fixtures, scripts and GPU')
    if not (reference/'verified.json').is_file():
        raise ValueError('Missing verified fixed results')


def compare_fixed(reference, rows):
    old = json.loads((reference/'verified.json').read_text())
    if len(old) != len(rows):
        raise ValueError('Incomplete fixed reference')
    for a, b in zip(old, rows):
        for key in ('arm', 'case', 'limit', 'experts', 'cached', 'signature'):
            if a[key] != b[key]:
                raise ValueError(f"{b['arm']} {b['case']} differs from fixed reference in {key}")


def tail_budget(label,variant='standard'):
    if variant in ('matchedextraloan','matchedslotchat','matcheddepth13','matcheddepth12','matchedgate','matchedfp8three','matchedhistorychat','matchedchat','matchedvisible','matchedfork','matchedforkslot','matchedforkdepth','matchedforkgate','matchedforkfp8','matchedforkhistory','matchedblocks','matchedblocksfixed'):
        # Leave room for saved conversation state and desktop variability.
        return '6.50' if label.startswith('16-') else '22.11'
    if variant.startswith('matched'):
        # Match the 2001 / 6670 slots observed with automatic sizing.
        return '6.70' if label.startswith('16-') else '22.30'
    return '6.0' if label.startswith('16-') else '21.6'


def check_capacity(log, label, variant='standard'):
    # m5.cu allocates an equal whole number of expert slots per layer.
    expected = int(float(tail_budget(label,variant)) * 1e9) // (29 * 3342336) * 29
    match = re.search(r'm5: (\d+) of the 14848 experts of 29 layers have a place', log)
    actual = int(match[1]) if match else None
    if actual != expected:
        raise ValueError(f'{label}: expected {expected} expert slots, got {actual}')


def matched_chat(env,label,medium,variant='matchedchat'):
    # A runs the standard single-stream prefill with no conversation state.
    # B budgets the checkpoints before sizing the same expert cache.
    env.update(M5_PROFILE='short',ENGINE_STAMPS='1')
    if medium=='branchchat':
        env['M5_TRACE_PREFIX']='1'
    if variant in ('matchedslotchat','matcheddepth13','matcheddepth12','matchedgate','matchedfp8three','matchedhistorychat','matchedfork','matchedforkslot','matchedforkdepth','matchedforkgate','matchedforkfp8','matchedforkhistory','matchedblocks','matchedblocksfixed') or label.endswith('-b'):
        env.update(M5_REPEAT_CACHE='1',M5_APPEND_CACHE='1',M5_PREFIX_ANCHOR='1',
                   M5_BRANCH_CACHE='1',M5_TWO_ANCHORS='1',M5_SHORT_ANCHOR='1',
                   M5_WIDE_TAIL='1',M5_WIDE_EDIT='1',M5_WIDE_BRANCH='1',M5_WIDE_LIMIT='1024',
                   M5_GQ_CAP='1',M5_GQ_HALF='1',M5_EXTRA_LOAN='1')
    return ['--expert-cache-gb',tail_budget(label,'matchedchat')]


def tail_settings(env, flags, label, fixed=False, adaptive=False, edge=None, chat75=False):
    env.update(M5_PROFILE='short', ENGINE_STAMPS='1', M5_REPEAT_CACHE='1',
               M5_APPEND_CACHE='1', M5_PREFIX_ANCHOR='1', M5_BRANCH_CACHE='1', M5_TWO_ANCHORS='1')
    if fixed:
        flags.extend(['--spec-fixed', '1'])
    if fixed or adaptive:
        flags.extend(['--copy-min', '0'])
    if chat75 == 'branchchat':
        env.update(M5_WIDE_TAIL='1',M5_WIDE_EDIT='1',M5_TRACE_PREFIX='1')
        if label.endswith('-b'):
            env['M5_WIDE_BRANCH']='1'
        return ['--expert-cache-gb', tail_budget(label)]
    if chat75 == 'editchat':
        env.update(M5_WIDE_TAIL='1',M5_TRACE_PREFIX='1')
        if label.endswith('-b'):
            env['M5_WIDE_EDIT']='1'
        return ['--expert-cache-gb', tail_budget(label)]
    if chat75 == 'widelimit':
        env['M5_WIDE_TAIL']='1'
        if label.endswith('-b'):
            env['M5_WIDE_LIMIT']='1024'
        return ['--expert-cache-gb', tail_budget(label)]
    if chat75 == 'wideturn':
        if label.endswith('-b'):
            env['M5_WIDE_TAIL']='1'
        return ['--expert-cache-gb', tail_budget(label)]
    if chat75 in ('shortanchor','anchorcross','longedit','widecheck','widechain','wideauto','wideodd','wideoddauto','wideedit','wideeditauto','widebranch','widebranchauto','wideedge','wideedgeauto','widepieces','widepiecesauto','widecap','widecapauto','widehalf','widehalfauto','anchorchat','anchordeep'):
        if chat75 in ('widechain','wideauto','wideodd','wideoddauto','wideedit','wideeditauto','widebranch','widebranchauto','wideedge','wideedgeauto','widepieces','widepiecesauto','widecap','widecapauto','widehalf','widehalfauto'):
            if fixed:
                env['M5_DRAFT_CHECK']='1'
            if chat75.startswith('widebranch'):
                env.update(M5_WIDE_TAIL='1',M5_WIDE_EDIT='1',M5_TRACE_PREFIX='1',
                           M5_TRACE_LOANS='1',M5_GQ_CAP='1',M5_GQ_HALF='1',M5_EXTRA_LOAN='1')
                if label.endswith('-b'):
                    env['M5_WIDE_BRANCH']='1'
            elif chat75.startswith('wideedit'):
                env['M5_WIDE_TAIL']='1'
                if label.endswith('-b'):
                    env['M5_WIDE_EDIT']='1'
            elif chat75.startswith('widehalf'):
                env.update(M5_WIDE_TAIL='1',M5_WIDE_LIMIT='8192',M5_TRACE_LOANS='1',M5_GQ_CAP='1')
                if label.endswith('-b'):
                    env['M5_GQ_HALF']='1'
            elif chat75.startswith('widecap'):
                env.update(M5_WIDE_TAIL='1',M5_WIDE_LIMIT='8192',M5_TRACE_LOANS='1')
                if label.endswith('-b'):
                    env['M5_GQ_CAP']='1'
            elif label.endswith('-b'):
                env['M5_WIDE_TAIL' if chat75.startswith(('wideodd','wideedge','widepieces')) else 'M5_WIDE_APPEND']='1'
                if chat75.startswith('widepieces'):
                    env['M5_WIDE_LIMIT']='8192'
                    env['M5_TRACE_LOANS']='1'
                if chat75.startswith('wideedge'):
                    env['M5_WIDE_LIMIT']='1024'
            return ['--expert-cache-gb', tail_budget(label)]
        if chat75 == 'widecheck':
            env['M5_DRAFT_CHECK']='1'
            if label.endswith('-b'):
                env['M5_WIDE_APPEND16']='1'
            return ['--expert-cache-gb', tail_budget(label)]
        if label.endswith('-cold'):
            for key in ('M5_REPEAT_CACHE','M5_APPEND_CACHE','M5_PREFIX_ANCHOR','M5_BRANCH_CACHE','M5_TWO_ANCHORS'):
                env.pop(key,None)
        if label.endswith('-b'):
            env['M5_SHORT_ANCHOR'] = '1'
        return ['--expert-cache-gb', tail_budget(label)]
    if chat75 in ('tailbonus','bonusmix'):
        return ['--expert-cache-gb', tail_budget(label)]
    if chat75 == 'taillayers':
        if label.endswith('-b'):
            flags.append('--fetch-layers')
    elif chat75 == 'tailfork':
        if label.endswith('-b'):
            env['M5_TIME_FORKS'] = '1'
    elif chat75 == 'tailcost':
        if label.endswith('-b'):
            flags.append('--mtp-full-cost')
    elif chat75 == 'tailpause':
        flags.extend(['--mtp-pause-rounds', '16' if label.endswith('-b') else '64'])
    elif label.endswith('-b'):
        flags.append('--short-tail-75' if chat75 or edge == 'tailswitch' else '--short-tail')
    return ['--expert-cache-gb', tail_budget(label)]


FIXED_LENGTHS = dict(dialog=193, dialogedit=195, prose=219, proseedit=217,
                     struct=245, structedit=245)


def check_windows(log, label, results, refs):
    windows = {key: (int(total), tuple(map(int, counts.split(',')))) for key, total, counts in
               re.findall(r'\[serve\] (\S+): (\d+) rounds, .*?windows of 1, 2, 4: (\d+, \d+, \d+); the copy 0 rounds;', log)}
    for r in results:
        name = r['case']
        total, counts = windows.get(r['id'], (0, (0, 0, 0)))
        if (counts[2] or not counts[1] or sum(counts) != total or
                refs.setdefault(name, counts) != counts):
            raise ValueError(f'Unexpected MTP schedule {label} {name}')


def turns(long_answers=False):
    yield 'warm', 'Svara bara ja.'
    for tag, count in (('kort',32),('lang',280)):
        rows = [f"Order {i}: hylla {(i*17+2)%97}, antal {(i*31+5)%83}." for i in range(1,count+1)]
        if long_answers:
            yield tag+'0', "Här är dagens orderlista.\n" + '\n'.join(rows) + "\nVisa de första 24 ordrarna som en markdown-tabell med ordernummer, hylla och antal. Svara bara med tabellen."
            yield tag+'1', 'Hur många enheter har order 8? Svara bara med talet.'
            yield tag+'2', 'Ge nu de första 32 ordrarna som en JSON-array med nycklarna order, hylla och antal. Svara bara med JSON.'
            yield tag+'3', 'Vilken hylla har order 27? Svara bara med talet.'
            yield tag+'4', 'Skriv de två ordernummer jag har frågat om separat, med komma mellan.'
            continue
        yield tag+'0', "Här är dagens orderlista. Svara bara med det efterfrågade talet.\n" + '\n'.join(rows) + "\nVilken hylla har order 8?"
        yield tag+'1', 'Hur många enheter har samma order? Svara bara med talet.'
        yield tag+'2', f'Vilken hylla har order {count-3}? Svara bara med talet.'
        yield tag+'3', 'Skriv de två ordernumren vi har talat om, separerade med komma.'
        yield tag+'4', 'Sammanfatta de båda ordrarna i en liten tabell med hylla och antal.'


def edit_turns():
    yield 'warm','Svara bara ja.'
    for count in (32,81,158,270):
        rows = [f"Order {i}: hylla {(i*17+2)%97}, antal {(i*31+5)%83}." for i in range(1,count+1)]
        base = "Här är dagens orderlista. Ge korta svar på svenska.\n" + '\n'.join(rows)
        question = base + f"\nVilken hylla har order {count-4}?"
        yield f'seed{count}', question
        yield f'extend{count}', question + ' Svara bara med numret på hyllan och utelämna all annan text.'
        other = base + f"\nHur många enheter har order {count-8}?"
        yield f'rewrite{count}', other
        yield f'clarify{count}', other + ' Skriv svaret som ett heltal utan enhet eller förklaring.'
        yield f'follow{count}', 'På vilken hylla står den ordern? Svara bara med numret.'


def run_turns(root, label, api, labels, long_answers, edits=False, branch=False):
    cases = list(edit_turns() if edits else turns(long_answers))
    title = 'Svenska chattredigeringar' if edits else 'Flerturschatt'
    if branch: title='Tidigare kontrollpunkt'
    variant=json.loads((root/'manifest.json').read_text()).get('variant')
    if variant in ('matchedblocks','matchedblocksfixed'):
        title='Experthämtning 64 mot 128 block' + (' fast MTP' if variant=='matchedblocksfixed' else '')
    elif variant=='matchedslotchat':
        title='Chatt med träffräknare vid 16 GB'
    elif variant=='matchedhistorychat':
        title='Experthistorik med adaptivt MTP-val'
    elif variant=='matchedfp8three':
        title='FP8 vid tre positioner'
    elif variant=='matchedgate':
        title='MTP efter verifierad acceptans'
    elif variant in ('matcheddepth13','matcheddepth12'):
        title=f'MTP 1 mot {variant[-1]} utan profilering'
    elif variant=='matchedforkfp8':
        title='FP8 och experttrafik vid fast bredd tre'
    elif variant=='matchedforkhistory':
        title='MTP och experter före första text'
    elif variant=='matchedforkgate':
        title='Experttrafik med adaptivt MTP-val'
    elif variant=='matchedforkdepth':
        title='MTP 1 mot 3, experttrafik per bredd'
    elif variant=='matchedforkslot':
        title='GPU-väntan med och utan träffräknare'
    elif variant=='matchedfork':
        title='GPU-väntan före synlig text'
    elif variant=='matchedvisible':
        title='Experttrafik före synlig text'
    elif variant=='matchedchat':
        title='Samlad chattmätning'
    for i, (name, question) in enumerate(cases,1):
        if (root.parent/'codex-chat'/'interactive.flag').exists():
            raise RuntimeError('Chat reserved')
        if name=='warm' or (not name.startswith('follow') if edits else name.endswith('0')):
            history=[]
        history.append(dict(role='user',content=question))
        r=api['request'](dict(messages=history,reasoning_effort='low',max_tokens=32 if name=='warm' else 2048 if long_answers else 1024),history=history)
        with (root/(label+'.jsonl')).open('a') as log:
            print(json.dumps(dict(r,case=name)),file=log)
        u=r['usage']
        print(f"Fas 4/5 {title} | Steg 3/4 HTTP {labels.index(label)*len(cases)+i}/{len(labels)*len(cases)}"
              f" | {label} {name} cache={u['prompt_tokens_details']['cached_tokens']}/{u['prompt_tokens']}"
              f" first={r['first']:.1f} ms text={r['first_visible']} stop={r['finish']}",flush=True)
        if name!='warm' and (not history[-1]['content'].strip() or r['finish']!='stop'):
            raise ValueError(f'Incomplete chat answer {name}')


def chat_cases(short, medium):
    cases = json.loads(tail_questions(short, medium).read_text(encoding='utf8'))
    if medium in ('tailstage','tailpause','tailcost','tailfork','taillayers','tailbonus'):
        cases = [(name, text) for name, text in cases if name in ('warm','prose','proseedit')]
        if len(cases) != 3:
            raise ValueError('Missing prose pair')
    return cases


def run_tail(root, label, api, labels, fixed=False, adaptive=False, chat75=False, long75=False,medium=False):
    if medium in ('wideturn','widelimit','editchat','branchchat'):
        return run_turns(root,label,api,labels,medium=='widelimit',medium in ('editchat','branchchat'),medium=='branchchat')
    title = 'Fast MTP' if fixed else 'Synlig text'
    if adaptive:
        title = 'Adaptiv MTP'
    if chat75: title = 'Chatt 75'
    if long75: title = 'Chatt 512'
    if medium: title = 'Chatt 100 ord'
    if medium in ('tailstage','tailpause','tailcost','tailfork','taillayers','tailbonus'): title = 'MTP till synlig text'
    if medium == 'bonusmix': title = 'Expertbonus fast MTP' if fixed else 'Expertbonus nya uppgifter'
    if medium in ('anchorchat','anchordeep'): title = 'Korta prefix chatt'
    if medium == 'tailbonus': title = 'Expertbonus 348'
    if medium == 'taillayers': title = 'Expertcache per lager'
    if medium == 'tailfork': title = 'Experttid'
    if medium == 'tailcost': title = 'MTP historikkostnad'
    if medium == 'tailpause': title = 'MTP paus 64/16'
    cases = chat_cases(fixed or adaptive or chat75, medium)
    for i, (name, prompt) in enumerate(cases, 1):
        if (root.parent/'codex-chat'/'interactive.flag').exists():
            raise RuntimeError('Chat reserved')
        r = api['request'](dict(messages=[dict(role='user', content=prompt)],
                                reasoning_effort='low', max_tokens=32 if name=='warm' else (2048 if medium=='bonusmix' else 512 if long75 else 1536 if medium else 4096)))
        with (root/(label+'.jsonl')).open('a') as log:
            print(json.dumps(dict(r, case=name)), file=log)
        u = r['usage']
        print(f"Fas 3/5 {title} | Steg 3/4 HTTP {labels.index(label)*len(cases)+i}/{len(labels)*len(cases)}"
              f" | {label} {name} {u['completion_tokens']} token {u['tokens_per_second']} tok/s"
              f" first={r['first']:.1f} ms text={r['first_visible']} stop={r['finish']}", flush=True)
        if medium in ('anchorchat','anchordeep'):
            check_anchor_chat(r,label,medium,name)
        else:
            check_tail(r, name, fixed or adaptive or chat75, medium != "bonusmix")


def check_anchor_chat(r,label,medium,name):
    u = r['usage']
    n = u['prompt_tokens']
    cached = u['prompt_tokens_details']['cached_tokens']
    deep = medium == 'anchordeep'
    expected = 0
    if name != 'warm':
        group = ('desk','train','shop').index(name[:-1])
        lengths = (57,88,108) if deep else (50,73,98)
        if n != lengths[group]:
            raise ValueError(f'Changed prompt length {name} {n}')
        if not label.endswith('-cold') and not name.endswith('0'):
            expected = ((48,80,96) if deep and label.endswith('-b') else (32,64,64))[group]
    if cached != expected:
        raise ValueError(f'Unexpected short chat prefix {cached}/{n} for {name}, expected {expected}')
    if r['channels']['text']['first'] != r['first_visible']:
        raise ValueError('Wrong visible channel')


def check_tail(r, name, short=False, grouped=True):
    u = r['usage']
    n = u['prompt_tokens']
    if grouped and short and name != 'warm' and n != FIXED_LENGTHS[name]:
        raise ValueError(f'{name} prompt length changed')
    expected = 128 if name.endswith('edit') else 0
    if grouped and name != 'warm' and not (193 <= n <= 255 and n % 2):
        raise ValueError(f'{name} does not exercise tail grouping')
    if u['prompt_tokens_details']['cached_tokens'] != expected:
        raise ValueError(f'{name} unexpected prefix length')
    if r['channels']['text']['first'] != r['first_visible']:
        raise ValueError(f'{name} first visible event was not answer text')


def width_cases(edge=False):
    if edge == 'tailswitch':
        yield 'warm', 0, 0
        widths = [73, 75, 65, 127, 71, 77]
        for start, order in [(5400, widths), (21500, widths[::-1])]:
            for width in [0, *order]:
                yield f'{start}-{width}', start, width
        return
    if edge:
        # Reverse each order on a separate passage and rotate the second pair.
        yield 'warm', 0, 0
        if edge == 'tailvalidate':
            widths = [71, 73, 75, 77, 79, 81, 95, 127]
            starts = (4700, 11400, 20200, 28300)
        else:
            widths = list(range(65, 80, 2))
            starts = (3200, 9200, 17200, 25200)
        rotated = widths[4:] + widths[:4]
        for start, order in zip(starts,
                                (widths, widths[::-1], rotated, rotated[::-1])):
            for width in [0, *order]:
                yield f'{start}-{width}', start, width
        return
    widths = [65, 79, 81, 95, 97, 111, 113, 117, 127]
    yield 'warm', 0, 0
    for start, order in [(1500, widths), (6500, reversed(widths))]:
        for width in [0, *order]:
            yield f'{start}-{width}', start, width


def anchor_cases(mode='shortanchor'):
    if mode in ('widepieces','widepiecesauto','widecap','widecapauto','widehalf','widehalfauto'):
        yield 'warm', 700, 25, 0, 0, 0
        pos=8192
        yield 'seed8192',1200,pos,0,0,0
        for span in (1032,2048,4103,8192,17):
            boundary=pos//8*8
            yield f'add{span}',1200,boundary+span,pos,boundary if mode.startswith(('widecap','widehalf')) else 0,boundary
            pos=boundary+span
        return
    if mode in ('wideedge','wideedgeauto'):
        yield 'warm', 700, 25, 0, 0, 0
        for start,n in ((1200,384),(6800,8192)):
            yield f'seed{n}',start,n,0,0,0
            pos=n
            for case,span,hit in [('add',1024,True),('tail',1031,True),('over',1032,False),
                                  ('resume',9,True),('edit',64,False),('again',1024,True)]:
                boundary=pos//8*8
                yield f'{case}{n}',start,boundary+span,pos-int(case=='edit'),0,boundary if hit else 0
                pos=boundary+span
        return
    if mode in ('widebranch','widebranchauto'):
        yield 'warm',700,25,0,0,0
        # The final GDP tile is too short to capture 32 rows back.
        yield 'tile',600,4128,0,0,0
        yield 'skip',600,4112,4096,0,0
        for n in (512,4096,8192,24000):
            pos=n-32
            yield f'seed{n}',800,n+5,0,0,0
            yield f'shrink{n}',800,pos+8,pos,0,pos
            yield f'grow{n}',800,pos+263,pos+3,0,pos
            yield f'before{n}',800,n+1,pos-1,0,0
            yield f'rejoin{n}',800,pos+40,pos,0,pos
            yield f'over{n}',800,pos+264,pos,0,0
            yield f'after{n}',800,pos+249,pos+232,0,pos+232
        return
    if mode in ('wideedit','wideeditauto'):
        yield 'warm',700,25,0,0,0
        for start,n in ((1200,384),(6800,8192)):
            yield f'seed{n}',start,n+1,0,0,0
            boundary=n
            for tail in range(1,8):
                # Replace every token after the saved boundary and extend.
                yield f'edit{n}-{tail}',start,boundary+16+tail%7+1,boundary,0,boundary
                boundary+=16
            yield f'before{n}',start,boundary+23,boundary-1,0,0
            boundary+=16
            yield f'last{n}',start,boundary+8,boundary+6,0,boundary
            boundary+=8
            yield f'aligned{n}',start,boundary+17,boundary-1,0,0
            boundary+=16
            yield f'resume{n}',start,boundary+18,boundary+1,boundary,boundary
        return
    if mode in ('wideodd','wideoddauto'):
        yield 'warm', 700, 25, 0, 0, 0
        for start,n in ((1200,384),(6800,4096)):
            yield f'seed{n}',start,n,0,0,0
            pos = n
            for width in (9,10,11,12,13,14,15,20):
                yield f'add{n}-{width}',start,pos+width,pos,0,pos//8*8
                pos += width
            yield f'edit{n}',start,pos+17,pos-1,0,0
            pos += 17
            yield f'resume{n}',start,pos+18,pos,0,pos//8*8
        return
    if mode in ('widechain','wideauto'):
        yield 'warm', 700, 25, 0, 0, 0
        for start,n in ((1200,384),(6800,4096)):
            yield f'seed{n}',start,n,0,0,0
            pos = n
            for width in (8,24,64,128,256):
                yield f'add{n}-{width}',start,pos+width,pos,0,pos
                pos += width
            yield f'edit{n}',start,pos+16,pos-1,0,0
            pos += 16
            yield f'odd{n}',start,pos+7,pos,0,0
            yield f'align{n}',start,pos+8,pos+7,0,0
            yield f'resume{n}',start,pos+24,pos+8,0,pos+8
        return
    if mode in ('longedit','widecheck'):
        yield 'warm', 700, 25, 0, 0, 0
        yield 'seed383', 1800, 383, 0, 0, 0
        yield 'edit383', 1800, 383, 350, 256, 256
        yield 'cross384', 1800, 384, 383, 0, 0
        for n in (384, 1024, 4096):
            if n > 384:
                yield f'seed{n}', 3100+n, n, 0, 0, 0
            yield f'edit{n}', 1800, n, n-16, 0, 0
            yield f'repeat{n}', 1800, n, n, n, n
            yield f'append{n}', 1800, n+16, n, 0, n if mode=='widecheck' else 0
        return
    if mode == 'anchorcross':
        # Rebuild the previous conversation after a switch, using the same IDs.
        for name,size,prefix,a,b in (
            ('warm',25,0,0,0),
            ('base',64,0,0,0),
            ('extend',109,64,64,64),
            ('deep',127,96,64,96),
            ('to128',128,127,0,0),
            ('to129',129,128,128,128),
            ('to127',127,127,0,0),
            ('deep2',118,96,64,96),
            ('large',265,118,0,0),
            ('branch256',270,256,256,256),
            ('branch128',150,128,128,128),
            ('back',127,127,0,0),
            ('save',106,96,64,96),
            ('switch',106,0,0,0),
            ('other',110,96,64,96),
            ('return',106,0,0,0),
            ('repeat',106,106,106,106),
            ('before',104,63,0,0),
            ('after',107,96,64,96),
        ):
            yield name,12000,size,prefix,a,b
        return
    # name, source index, total width, common prefix, stock hit, extended hit
    yield 'warm', 100, 25, 0, 0, 0
    for start, first in ((1600, 32), (7400, 64)):
        second = first + first//2
        n = second + 7
        for name, size, prefix, a, b in (
            ('seed', n, 0, 0, 0),
            ('deep', n+2, second, first, second),
            ('fallback', n, first, first, first),
            ('deep2', n-2, second, first, second),
            ('exact', n-2, n-2, n-2, n-2),
            ('shrink', second, second, first, first),
            ('append', n, second, second, second),
            ('deep3', n+1, second, first, second),
            ('reset', n, first-1, 0, 0),
        ):
            yield f'{first}-{name}', start, size, prefix, a, b


def expected_anchor(label,a,b):
    if label.endswith('-cold'):
        return 0
    return b if label.endswith('-b') else a


def run_anchor(root, source, label, api, labels, mode='shortanchor'):
    ids = [int(x) for x in (source.parent/'prompts/L32.ids').read_text().split(',') if x.strip()]
    title = 'Fas 4/5 Redigering' if mode in ('longedit','widecheck','widechain','wideauto','wideodd','wideoddauto','wideedit','wideeditauto','widebranch','widebranchauto','wideedge','wideedgeauto','widepieces','widepiecesauto','widecap','widecapauto','widehalf','widehalfauto') else 'Fas 3/5 Korta prefix'
    if mode.startswith('widehalf'): title='Fas 4/5 Två delar'
    if mode.startswith('widehalf') and json.loads((root/'manifest.json').read_text()).get('variant') in ('extraloan','matchedextraloan'):
        title='Fas 4/5 Expertlån med historik'
    if mode.startswith('widecap'): title='Fas 4/5 GDP-arbetsminne'
    if mode.startswith('widepieces'): title='Fas 4/5 Långa tillägg'
    if mode.startswith('widebranch'): title='Fas 4/5 Långa gränsfall'
    if mode.startswith('wideedit'): title='Fas 4/5 Redigering vid cachegränsen'
    if mode.startswith('wideedge'): title='Fas 4/5 Cachegräns'
    cases = list(anchor_cases(mode))
    saved = None
    prompt = []
    for i,(name,start,size,prefix,a,b) in enumerate(cases,1):
        if (root.parent/'codex-chat'/'interactive.flag').exists():
            raise RuntimeError('Chat reserved')
        old = prompt
        j = start+i*157
        if name == 'return':
            prompt = saved
        elif not prefix:
            prompt = [ids[0]] + ids[j:j+size-1]
        else:
            while prefix < len(old) and ids[j] == old[prefix]:
                j += 1
            prompt = old[:prefix] + ids[j:j+size-prefix]
        if name == 'save':
            saved = prompt.copy()
        r = api['request'](dict(prompt=prompt,max_tokens=32))
        u = r['usage']
        cached = u['prompt_tokens_details']['cached_tokens']
        if u['prompt_tokens']!=size or cached!=expected_anchor(label,a,b):
            raise ValueError(f'{label} {name} unexpected length or cache hit {cached}')
        with (root/(label+'.jsonl')).open('a') as log:
            print(json.dumps(dict(r,case=name)),file=log)
        print(f"{title} | Steg 3/4 HTTP {labels.index(label)*len(cases)+i}/{len(labels)*len(cases)}"
              f" | {label} {name} cache={cached} first={r['first']:.1f} ms",flush=True)


def check_width(r, width):
    u = r['usage']
    if u['prompt_tokens'] != 128 + width or u['prompt_tokens_details']['cached_tokens'] != (128 if width else 0):
        raise ValueError(f"Unexpected prefix for {r['id']} at width {width}")


def run_widths(root, source, label, api, labels, decode=False, edge=False):
    title = 'Generering' if decode else 'Gruppbredd'
    ids = [int(x) for x in (source.parent/'prompts/L32.ids').read_text().split(',') if x.strip()]
    if edge: title = 'Validering 75' if edge == 'tailvalidate' else '65-79 token'
    if edge == 'tailswitch': title = 'Växling 75'
    cases = list(width_cases(edge))
    for i, (name, start, width) in enumerate(cases, 1):
        if (root.parent/'codex-chat'/'interactive.flag').exists():
            raise RuntimeError('Chat reserved')
        prompt = [ids[0]] + ids[start:start+127+width] if start else ids[:128]
        r = api['request'](dict(prompt=prompt, max_tokens=128 if decode and width else 16))
        check_width(r, width)
        with (root/(label+'.jsonl')).open('a') as log:
            print(json.dumps(dict(r, case=name)), file=log)
        print(f"Fas 3/5 {title} | Steg 3/4 HTTP {labels.index(label)*len(cases)+i}/{len(labels)*len(cases)}"
              f" | {label} {name} first={r['first']:.1f} ms", flush=True)


def settings(total,limit):
    # card_mem counts the desktop. Reserve room for graphs allocated after the cache.
    if total < limit:
        raise ValueError(f'Cannot run {limit} MiB profile on {total} MiB')
    floor=math.ceil((total-limit+1152)*1048576/1e6)
    env={k:v for k,v in os.environ.items() if not k.startswith(('M5_','ENGINE_'))}
    env.update(ENGINE_CTX='32800',ENGINE_MEMFLOOR=str(floor),M5_LOGIT_CHECK='1',
               M5_ROUTE_EARLY='1',M5_SINGLE_BUFFER='1',M5_SELECT_MAX='8192',
               M5_STATIC_WALK='1',M5_SHARED_REDUCE='1',M5_I16_REG='1',
               M5_FIT_PIECES='1',M5_COMPACT_SCRATCH='1',M5_I16_FIXED='2',M5_GQ_FIT='1')
    if limit == 16384:
        env.update(M5_FIT_PIECES='2', M5_SELECT_MAX='16384')
    return env,['--soft-bits','--mix-group','--fetch-stats']

def long_cases(variant):
    return ('32k', '16k', '32k-alt') if variant.startswith(('matchedone384','matchedpause384','matchedslot384')) else ('32k',)


def run(root,source,label,api,labels,variant='standard'):
    def ids(name):
        return [int(x) for x in (source.parent/'prompts'/(name+'.ids')).read_text().split(',') if x.strip()]
    cases=[('warm',ids('conv'),32)]+[(k,ids(k),512) for k in ('conv','prose','struct')]
    prompts={'32k':ids('L32')}
    if variant.startswith(('matchedone384','matchedpause384','matchedslot384')):
        prompts.update({'16k':ids('L16'), '32k-alt':ids('L64')[:len(prompts['32k'])]})
        if len(prompts['32k-alt'])!=32368 or len(prompts['32k'])!=32368 or len(prompts['16k'])!=15984:
            raise ValueError('Unexpected long prompt length')
    length=384 if variant.startswith(('matchedloan384','matchedone384','matchedpause384','matchedslot384')) else 64
    cases.extend((name,prompts[name],length) for name in long_cases(variant))
    if variant.endswith('reverse') or (variant=='standard' and label.endswith('-b')):
        cases[1:]=reversed(cases[1:])
    title='Fas 3/5 VRAM' if variant=='standard' else 'Fas 4/5 GDP 32k'
    if variant.startswith('matchedslot384history'): title='Fas 4/5 Träffräknare mot experthistorik'
    elif variant.startswith('matchedslot384'): title='Fas 4/5 LRU mot träffräknare'
    if variant.startswith('matchedpause384'): title='Fas 4/5 MTP-pauser 64 mot 16'
    if variant.startswith('matchedone'): title='Fas 4/5 Adaptiv mot fast MTP'
    if variant.startswith('matchedloan'): title='Fas 4/5 Expertlån 32k'
    if variant.startswith('matchedloan384'): title='Fas 4/5 Expertlån 32k + 384'
    if variant.startswith('matchedloan384fixed'): title='Fas 4/5 Fast MTP 32k + 384'
    for index,(case,prompt,n) in enumerate(cases,1):
        if (root.parent/'codex-chat'/'interactive.flag').exists(): raise RuntimeError('Chat reserved')
        r=api['request'](dict(prompt=prompt,max_tokens=n))
        u=r['usage']
        if u['prompt_tokens']!=len(prompt) or u['prompt_tokens_details']['cached_tokens']!=0:
            raise ValueError('Prompt mismatch or cache hit')
        with (root/(label+'.jsonl')).open('a') as f:
            print(json.dumps(dict(r,case=case)),file=f)
        print(f"{title} | Steg 3/4 HTTP {labels.index(label)*len(cases)+index}/{len(labels)*len(cases)} | {label} {case} {u['completion_tokens']} token {u['tokens_per_second']} tok/s first={r['first']:.1f} ms",flush=True)

def check_overlap(f):
    if (f['shared_ns'] <= 0 or not 0 <= f['routed_last'] <= f['layers']
            or not 0 <= f['overlap_ns'] <= f['fetch_ns']
            or not 0 <= f['tail_ns'] <= f['shared_ns'] - f['overlap_ns']):
        raise ValueError(f'Inconsistent shared expert timings {f}')


def summarize(root,api,labels,tail=False,fixed=False,baseline=None,sweep=False,decode=False,edge=False,chat75=False,long75=False,medium=False):
    def rows(name):
        return [json.loads(x) for x in (root/name).read_text().splitlines()]
    stats=rows('measurements.jsonl')
    if [x['arm'] for x in stats]!=labels: raise ValueError('Incomplete run')
    refs={};out=[]
    window_refs = {}
    draft_refs = {}
    manifest=json.loads((root/'manifest.json').read_text())
    variant=manifest.get('variant','standard')
    routes=manifest.get('profile_routes',False)
    history_pair=variant.startswith('matchedslot384history')
    release_pair=history_pair or variant.startswith('matchedslot384release')
    fixed_loan=variant.startswith('matchedloan384fixed')
    for arm in stats:
        label=arm['arm']
        log=(root/(label+'.stderr')).read_text(errors='replace')
        events=api['events'](log)
        cache=re.search(r'(\d+) of the (\d+) experts .*have a place on the card \(([\d.]+) GB\)',log)
        if not cache or not 0<arm['peak']<=arm['limit']: raise ValueError('Invalid VRAM data')
        results=rows(label+'.jsonl')
        if variant in ('matchedblocks','matchedblocksfixed'):
            expected='64' if label.endswith('-b') else '128'
            if re.findall(r'\[serve\] fork-fetch-blocks=(\d+) time-forks=(\d+)',log)!=[(expected,'0')]:
                raise ValueError(f'Unexpected fetch configuration for {label}')
        if routes:
            for ext in ('start','end'):
                if len(list(root.glob(f'{label}.*.{ext}'))) != len(results):
                    raise ValueError('Missing decode traces. Compile with -DM5_TRACE_DECODE')
        if variant.startswith('matchedpause384'):
            check_capacity(log, label, variant)
            pause = '16' if label.endswith('-b') else '64'
            if arm['flags'] != ['--soft-bits','--mix-group','--fetch-stats','--mtp-pause-rounds',pause]:
                raise ValueError(f'Unexpected pause configuration for {label}')
        if variant.startswith('matchedone'):
            check_capacity(log, label, variant)
            if ('--spec-fixed' in arm['flags']) != label.endswith('-b'):
                raise ValueError(f'Unexpected draft configuration for {label}')
            if label.endswith('-b'):
                if arm['flags'][-4:] != ['--spec-fixed','1','--copy-min','0']:
                    raise ValueError('Expected fixed MTP without copying')
                check_windows(log,label,results,window_refs)
        if variant.startswith('matchedslot384'):
            check_capacity(log, label, variant)
        if fixed_loan or variant.startswith('matchedslot384fixed') or variant=='matchedblocksfixed':
            if arm['flags'][-4:]!=['--spec-fixed','1','--copy-min','0']:
                raise ValueError('Expected fixed MTP without copying')
            check_windows(log,label,results,window_refs)
        if tail:
            check_capacity(log, label, variant)
            if medium in ('shortanchor','anchorcross','longedit','widecheck','widechain','wideauto','wideodd','wideoddauto','wideedit','wideeditauto','widebranch','widebranchauto','wideedge','wideedgeauto','widepieces','widepiecesauto','widecap','widecapauto','widehalf','widehalfauto'):
                names = [c[0] for c in anchor_cases(medium)]
            elif medium in ('wideturn','widelimit','editchat','branchchat'):
                names=[name for name,_ in (edit_turns() if medium in ('editchat','branchchat') else turns(medium=='widelimit'))]
            elif sweep:
                names = [name for name, _, _ in width_cases(edge)]
            else:
                names = [name for name, _ in chat_cases(chat75 or fixed or baseline is not None, medium)]
            if [r['case'] for r in results] != names:
                raise ValueError('Missing or reordered case')
            flag = '--short-tail-75' if chat75 or long75 or medium or edge == 'tailswitch' else '--short-tail'
            if [f for f in arm['flags'] if f.startswith('--short-tail')] != ([flag] if label.endswith('-b') and medium not in ('tailpause','tailcost','tailfork','taillayers','tailbonus','bonusmix','shortanchor','anchorcross','longedit','widecheck','widechain','wideauto','wideodd','wideoddauto','wideedit','wideeditauto','widebranch','widebranchauto','wideedge','wideedgeauto','widepieces','widepiecesauto','widecap','widecapauto','widehalf','widehalfauto','anchorchat','anchordeep','wideturn','widelimit','editchat','branchchat') else []):
                raise ValueError('Unexpected tail flag')
            if medium=='tailcost' and arm['flags'].count('--mtp-full-cost') != int(label.endswith('-b')):
                raise ValueError('Unexpected MTP history cost flag')
            if medium=='tailpause':
                expected = '16' if label.endswith('-b') else '64'
                if arm['flags'][-2:] != ['--mtp-pause-rounds', expected]:
                    raise ValueError('Unexpected MTP pause')
            if edge == 'tailswitch' and ('--spec-fixed' in arm['flags']) != fixed:
                raise ValueError('Unexpected MTP mode')
            if fixed:
                if medium == 'bonusmix' and arm['flags'][-4:] != ['--spec-fixed','1','--copy-min','0']:
                    raise ValueError('Expected fixed one-draft schedule without copying')
                check_windows(log, label, results, window_refs)
            if medium in ('shortanchor','anchorcross','longedit','widecheck','widechain','wideauto','wideodd','wideoddauto','wideedit','wideeditauto','widebranch','widebranchauto','wideedge','wideedgeauto','widepieces','widepiecesauto','widecap','widecapauto','widehalf','widehalfauto'):
                for r, (_,_,size,_,a,b) in zip(results,anchor_cases(medium)):
                    u=r['usage']
                    if u['prompt_tokens']!=size or u['prompt_tokens_details']['cached_tokens']!=expected_anchor(label,a,b):
                        raise ValueError('Checkpoint mismatch')
                    if medium.startswith('widebranch'):
                        hits=re.findall(r'\[serve\] '+re.escape(r['id'])+r': branch-hit (\d+)',log)
                        if hits!=([str(b)] if b and label.endswith('-b') else []):
                            raise ValueError(f"Unexpected branch trace {label} {r['case']}")
            elif medium in ('wideturn','widelimit','editchat','branchchat'):
                previous=older=0
                for r in results:
                    u=r['usage']
                    name=r['case']
                    cached=u['prompt_tokens_details']['cached_tokens']
                    limit=(1024 if label.endswith('-b') else 256) if medium=='widelimit' else (256 if label.endswith('-b') else 0)
                    if variant in ('matchedslotchat','matcheddepth13','matcheddepth12','matchedgate','matchedfp8three','matchedhistorychat','matchedchat','matchedvisible','matchedfork','matchedforkslot','matchedforkdepth','matchedforkgate','matchedforkfp8','matchedforkhistory','matchedblocks','matchedblocksfixed'):
                        limit=1024 if variant in ('matchedslotchat','matcheddepth13','matcheddepth12','matchedgate','matchedfp8three','matchedhistorychat','matchedfork','matchedforkslot','matchedforkdepth','matchedforkgate','matchedforkfp8','matchedforkhistory','matchedblocks','matchedblocksfixed') or label.endswith('-b') else 0
                    boundary=previous//8*8
                    added=u['prompt_tokens']//8*8-boundary
                    expected=boundary if 8<=added<=limit and name!='warm' and not name.endswith('0') else 0
                    if medium in ('editchat','branchchat'):
                        if variant not in ('matchedchat','matchedvisible'): limit=256
                        checks=re.findall(r'\[serve\] '+re.escape(r['id'])+r': prefix-check previous=(\d+) common=(\d+) boundary=(\d+) eligible=(\d+)',log)
                        if len(checks)!=1: raise ValueError(f'Missing prefix trace {name}')
                        prior,common,saved,eligible=map(int,checks[0])
                        cold=variant in ('matchedchat','matchedvisible') and label.endswith('-a')
                        if cold:
                            if prior or common or saved or eligible: raise ValueError('Unexpected cold state')
                        elif prior!=previous or common>min(prior,u['prompt_tokens']) or (not name.startswith('seed') and (saved!=boundary or eligible!=int(boundary>0 and 8<=added<=limit))):
                            raise ValueError(f'Unexpected checkpoint {label} {name} {checks}')
                        needed=boundary if medium=='branchchat' or label.endswith('-b') else prior
                        expected=boundary if eligible and common>=needed else 0
                        r['prefix']=dict(previous=prior,common=common,boundary=saved,eligible=eligible)
                        if medium=='branchchat':
                            use_old=not expected and older and common>=older and 8<=u['prompt_tokens']//8*8-older<=limit
                            hits=re.findall(r'\[serve\] '+re.escape(r['id'])+r': branch-hit (\d+)',log)
                            if hits!=([str(older)] if use_old else []): raise ValueError(f'Bad branch {label} {name}')
                            if use_old: expected=older
                            r['prefix']['branch']=older if use_old else 0
                            if not expected:
                                older=u['prompt_tokens']//8*8-32 if label.endswith('-b') and name!='warm' else 0
                    if cached != expected or (name!='warm' and (r['finish']!='stop' or not r['channels']['text']['chars'])):
                        raise ValueError(f'Invalid chat result {name}')
                    previous=u['prompt_tokens']
            elif medium in ('anchorchat','anchordeep'):
                for r in results:
                    check_anchor_chat(r,label,medium,r['case'])
                    if r['case']!='warm' and (r['finish']!='stop' or r['first_visible'] is None):
                        raise ValueError('Expected complete chat answers')
            elif sweep:
                for r, (_, _, width) in zip(results, width_cases(edge)):
                    check_width(r, width)
            else:
                for r in results:
                    check_tail(r, r['case'], chat75 or fixed or baseline is not None, medium != 'bonusmix')
        else:
            expected_cases={'warm','conv','prose','struct',*long_cases(variant)}
            if len(results)!=len(expected_cases) or {r['case'] for r in results}!=expected_cases:
                raise ValueError('Missing case')
        for r in results:
            e=events[r['id']]
            u=r['usage']
            sig=[r['request_sha'],r['finish'],u['completion_tokens'],e['output-ids'],e['prefill-logits'],
                 [x['hash'] for x in r['channels'].values()]]
            if refs.setdefault(r['case'],sig)!=sig: raise ValueError(f"Mismatch {label} {r['case']}")
            out.append(dict(arm=label,case=r['case'],limit=arm['limit'],peak=arm['peak'],experts=int(cache[1]),
                            cache_gb=float(cache[3]),tokens=u['completion_tokens'],speed=u['tokens_per_second'],
                            first=r['first'],wall=r['wall'],signature=sig))
            depth_pair = variant in ('matcheddepth13','matcheddepth12','matchedgate','matchedfp8three','matchedhistorychat')
            if variant in ('matchedgate','matchedforkgate','matchedforkhistory','matchedfp8three','matchedhistorychat'):
                fp8 = variant=='matchedfp8three'
                if ('--fp8-three' in arm['flags']) != (fp8 and label.endswith('-b')):
                    raise ValueError(f'Unexpected FP8 flag for {label}')
                prefix = r'\[serve\] '+re.escape(r['id'])+': '
                gate = re.findall(prefix+r'gate-depth boundary=(-?\d+) width3=(\d+) observed=(\d+)',log)
                if len(gate) != int(fp8 or variant in ('matchedhistorychat','matchedforkhistory') or label.endswith('-b')):
                    raise ValueError(f'Unexpected gate state {label} {gate}')
                if gate:
                    gate_round,width3,observed = map(int,gate[0])
                    n = e['rounds']
                    if gate_round==-1 and r['case']=='warm' and r['first_visible'] is None:
                        gate_round=n
                    groups = re.findall(prefix+r'\d+ rounds, [\d.]+ words a round; windows of 1, 2, 4: (\d+), (\d+), (\d+);', log)
                    if (not 0 <= gate_round <= n or width3!=observed or width3>max(n-gate_round-16,0)
                            or len(groups)!=1 or sum(map(int,groups[0]))+width3!=n):
                        raise ValueError(f'Invalid gate counters {label} {gate}')
                    out[-1].update(phase_round=gate_round,width3=width3)
            if depth_pair or variant=='matchedslotchat':
                bonus = re.findall(r'\[serve\] '+re.escape(r['id'])+r': decode-bonus (\d+)',log)
                enabled = label.startswith('16-') if depth_pair else label=='16-b'
                credit = '232' if variant=='matchedhistorychat' and label=='16-b' else '116'
                if bonus != ([credit] if enabled else []) or 'fetch' in e or 'emitted' in e:
                    raise ValueError(f'Unexpected slot chat configuration for {label}')
                out[-1].update(rounds=e['rounds'], chars=r['channels']['text']['chars'])
                if variant in ('matcheddepth13','matcheddepth12'):
                    depth = variant[-1] if label.endswith('-b') else '1'
                    if arm['flags'][-4:] != ['--spec-fixed',depth,'--copy-min','0']:
                        raise ValueError(f'Unexpected draft settings for {label}')
                    prefix = r'\[serve\] '+re.escape(r['id'])+': '
                    groups = re.findall(prefix+r'\d+ rounds, [\d.]+ words a round; windows of 1, 2, 4: (\d+), (\d+), (\d+); the copy 0 rounds;', log)
                    expected = tuple(str(e['rounds'] if depth==n else 0) for n in ('0','1','3'))
                    three = re.findall(prefix+r'width three rounds (\d+) of (\d+)',log)
                    expected_three = [(str(e['rounds']),str(e['rounds']))] if depth=='2' else []
                    if groups != [expected] or three != expected_three or e['rounds'] <= 0:
                        raise ValueError(f'Unexpected verification widths for {label}')
                    out[-1]['fixed_depth'] = int(depth)
            if variant.startswith('matchedslot384'):
                bonus = re.findall(r'\[serve\] '+re.escape(r['id'])+r': decode-bonus (\d+)',log)
                enabled = label == '16-b' if release_pair else label.endswith('-b')
                expected_bonus = ['116'] if enabled else []
                if history_pair:
                    expected_bonus = {'16-a':['116'],'16-b':['232']}.get(label,[])
                if bonus != expected_bonus:
                    raise ValueError(f'Unexpected slot policy for {label}')
                if release_pair:
                    if 'fetch' in e or 'emitted' in e or '--fetch-stats' in arm['flags']:
                        raise ValueError('Unexpected profiling in release comparison')
                    length = 32 if r['case']=='warm' else 384 if r['case'] in long_cases(variant) else 512
                    if u['completion_tokens'] != length or r['finish'] != 'length':
                        raise ValueError('Incomplete release comparison')
                    out[-1].update(rounds=e['rounds'])
                else:
                    out[-1].update(fetch=e['fetch'], rounds=e['rounds'])
            if variant.startswith('matchedpause384'):
                counters = re.findall(r'\[serve\] ' + re.escape(r['id']) +
                                      r': (\d+) rounds, .*?the copy (\d+) rounds; paused: the drafter (\d+) rounds', log)
                if len(counters) != 1:
                    raise ValueError(f'Missing pause counters for {label}')
                rounds, copied, paused = map(int, counters[0])
                if rounds != e['rounds'] or max(copied, paused) > rounds:
                    raise ValueError(f'Invalid pause counters for {label}')
                out[-1].update(rounds=rounds, copied=copied, paused=paused)
            if not tail and not release_pair and r['case'] in long_cases(variant) and variant.startswith(('matchedloan384','matchedone384','matchedpause384','matchedslot384')):
                t=e['emitted']
                if len(t)!=384 or t!=sorted(t) or u['completion_tokens']!=384 or r['finish']!='length':
                    raise ValueError(f'Incomplete long decode {label}')
                out[-1].update(fetch=e['fetch'],rounds=e['rounds'],engine_ms={k:t[k-1] for k in (1,64,128,256,384)})
            if (variant in ('matchedvisible','matchedfork','matchedforkslot','matchedforkdepth','matchedforkgate','matchedforkfp8','matchedforkhistory','matchedblocks','matchedblocksfixed') or medium in ('tailstage','tailpause','tailcost','tailfork','taillayers','tailbonus')) and r['case']!='warm':
                entries = re.findall(r'\[serve\] '+re.escape(r['id'])+r': visible-boundary ([^\r\n]+)',log)
                if len(entries)!=1 or r['finish']!='stop' or r['first_visible'] is None:
                    raise ValueError('Expected exactly one visible boundary and a complete response')
                mid = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',entries[0])}
                if not (1 <= mid['token'] <= mid['words']+1 <= u['completion_tokens']+4 and
                        0 < mid['rounds'] <= e['rounds'] and 0 <= mid['fetch_bytes'] <= e['fetch']['fetch_bytes']):
                    raise ValueError('Inconsistent counters at visible boundary')
                if variant in ('matchedvisible','matchedfork','matchedforkslot','matchedforkdepth','matchedforkgate','matchedforkfp8','matchedforkhistory','matchedblocks','matchedblocksfixed'):
                    if 'phase_round' in out[-1] and mid['rounds']!=out[-1]['phase_round']:
                        raise ValueError('Gate and profile disagree on visible boundary')
                    total=e['fetch']
                    if any(not 0<=mid[k]<=total[k] for k in ('card_fetches','card_choices','host_fetches')) or (
                            mid['card_fetches']>mid['card_choices'] or
                            mid['fetch_bytes']!=(mid['card_fetches']+mid['host_fetches'])*total['expert_bytes']):
                        raise ValueError('Invalid expert counters before visible text')
                    out[-1].update(fetch=total,first_engine_ms=e['emitted'][0])
                out[-1].update(boundary=mid, rounds=e['rounds'], fetch_bytes=e['fetch']['fetch_bytes'],
                               visible_engine_ms=e['emitted'][mid['token']-1])
            if fixed_loan or variant=='matchedforkfp8' or variant.startswith('matchedslot384fixed') or medium in ('widecheck','widechain','wideodd','wideedit','widebranch','wideedge','widepieces','widecap','widehalf'):
                drafts = re.findall(r'\[serve\] '+re.escape(r['id'])+r': draft-check: ([0-9a-f]{16}) drafts=(\d+)',log)
                if len(drafts)!=1 or int(drafts[0][1])<=0 or draft_refs.setdefault(r['case'],drafts[0])!=drafts[0]:
                    raise ValueError(f"Different draft decisions {label} {r['case']}")
                out[-1]['draft']=drafts[0]
            if medium in ('anchorchat','anchordeep','wideturn','widelimit','editchat','branchchat'):
                out[-1]['prompt_tokens']=u['prompt_tokens']
                if medium in ('editchat','branchchat'): out[-1]['prefix']=r['prefix']
            if medium in ('bonusmix','shortanchor','anchorcross','longedit','widecheck','widechain','wideauto','wideodd','wideoddauto','wideedit','wideeditauto','widebranch','widebranchauto','wideedge','wideedgeauto','widepieces','widepiecesauto','widecap','widecapauto','widehalf','widehalfauto','anchorchat','anchordeep'):
                out[-1].update(rounds=e['rounds'],fetch_bytes=e['fetch']['fetch_bytes'])
            if medium in ('taillayers','tailbonus','bonusmix'):
                active = medium in ('tailbonus','bonusmix') or json.loads((root/'manifest.json').read_text())['mode']=='tailbonuscheck'
                bonus = re.findall(r'\[serve\] '+re.escape(r['id'])+r': decode-bonus (\d+)',log)
                if bonus != (['348'] if active and label.endswith('-b') else []):
                    raise ValueError('Unexpected GPU reuse bonus')
            if routes and manifest.get('history_low'):
                bonus = re.findall(r'\[serve\] '+re.escape(r['id'])+r': decode-bonus (\d+)',log)
                if bonus != (['232'] if label.startswith('16-') else []):
                    raise ValueError(f'Unexpected expert history for {label}')
            if medium == 'taillayers' or routes:
                enabled = routes or label.endswith('-b')
                lines = re.findall(r'\[serve\] '+re.escape(r['id'])+r': fetch-layer ([^\r\n]+)',log)
                if len(lines) != 29 * enabled or arm['flags'].count('--fetch-layers') != int(enabled):
                    raise ValueError('Unexpected expert layer profiling state')
                if enabled:
                    layers = [{k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)} for line in lines]
                    if [x['layer'] for x in layers] != list(range(29)):
                        raise ValueError('Missing or reordered expert layers')
                    for key in ('card_fetches','card_miss_layers','card_choices'):
                        if sum(x[key] for x in layers) != e['fetch'][key]:
                            raise ValueError(f'Layer totals differ for {key}')
                    if any(not x['card_miss_layers'] <= x['card_fetches'] <= x['card_choices'] for x in layers):
                        raise ValueError('Inconsistent per-layer counts')
                    out[-1]['layers'] = layers
            if medium == 'tailfork' or variant in ('matchedfork','matchedforkslot','matchedforkdepth','matchedforkgate','matchedforkfp8','matchedforkhistory'):
                timed = variant in ('matchedforkslot','matchedforkdepth','matchedforkgate','matchedforkfp8','matchedforkhistory') or label.endswith('-b')
                if variant in ('matchedforkslot','matchedforkdepth','matchedforkgate','matchedforkfp8','matchedforkhistory'):
                    bonus = re.findall(r'\[serve\] '+re.escape(r['id'])+r': decode-bonus (\d+)',log)
                    enabled = label.startswith('16-') if variant!='matchedforkslot' else label=='16-b'
                    credit = '232' if variant=='matchedforkhistory' and label=='16-b' else '116'
                    if bonus != ([credit] if enabled else []):
                        raise ValueError(f'Unexpected slot bonus for {label}')
                    out[-1]['decode_bonus'] = int(bonus[0]) if bonus else 0
                if variant in ('matchedforkdepth','matchedforkfp8'):
                    depth = 3 if label.endswith('-b') else 1
                    if variant=='matchedforkfp8':
                        depth = 2
                        if ('--fp8-three' in arm['flags']) != label.endswith('-b'):
                            raise ValueError(f'Unexpected FP8 setting for {label}')
                        out[-1]['fixed_depth'] = depth
                    if arm['flags'][-4:]!=['--spec-fixed',str(depth),'--copy-min','0']:
                        raise ValueError('Wrong draft depth')
                    audit = re.findall(r'\[serve\] '+re.escape(r['id'])+r': fork-width width=(\d+) layers=(\d+)',log)
                    if audit != [(str(depth+1), str(28*e['rounds']))]:
                        raise ValueError(f'Unexpected widths for {label}: {audit}')
                entries = re.findall(r'\[serve\] '+re.escape(r['id'])+r': fork-times ([^\r\n]+)',log)
                if len(entries) != int(timed):
                    raise ValueError('Unexpected fork profiling state')
                if entries:
                    ft = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',entries[0])}
                    if ft['bad'] or ft['layers'] != 28 * e['rounds'] or not 0 <= ft['exposed_ns'] <= min(ft['late_ns'],ft['fetch_ns']):
                        raise ValueError(f'Invalid fork counters {ft}')
                    if variant in ('matchedforkfp8','matchedforkhistory'):
                        check_overlap(ft)
                    out[-1]['fork'] = ft
                if variant in ('matchedfork','matchedforkslot','matchedforkdepth','matchedforkgate','matchedforkfp8','matchedforkhistory') and r['case']!='warm':
                    early=re.findall(r'\[serve\] '+re.escape(r['id'])+r': visible-forks ([^\r\n]+)',log)
                    if len(early)!=int(timed):
                        raise ValueError('Unexpected visible fork counters')
                    if early:
                        vf={k:int(n) for k,n in re.findall(r'(\w+)=(\d+)',early[0])}
                        if (vf['bad'] or vf['layers']!=28*mid['rounds'] or
                                not 0<=vf['exposed_ns']<=min(vf['late_ns'],vf['fetch_ns']) or
                                any(vf[k]>ft[k] for k in ft)):
                            raise ValueError(f'Invalid visible fork counters {vf}')
                        if variant in ('matchedforkfp8','matchedforkhistory'):
                            check_overlap(vf)
                            if ft['layers']>vf['layers']:
                                check_overlap({k:ft[k]-vf[k] for k in ft})
                        out[-1]['visible_fork']=vf
            if long75 and r['case']!='warm':
                times = e['emitted']
                if (len(times)!=512 or u['completion_tokens']!=512 or r['finish']!='length'
                        or abs(times[0]-u['ttft_ms'])>.02 or times!=sorted(times)):
                    raise ValueError(f"Expected 512 ordered token timestamps for {label} {r['case']}")
                out[-1]['engine_ms'] = {k:times[k-1] for k in (1,128,256,512)}
            if decode and r['case']!='warm' and not r['case'].endswith('-0'):
                times = e['emitted']
                if len(times) != u['completion_tokens'] or any(a > b for a,b in zip(times,times[1:])):
                    raise ValueError(f"Bad token timestamps for {label} {r['case']}")
                out[-1]['interval_ms'] = [times[end-1]-times[start-1] if end <= len(times) else None
                                          for start,end in ((1,16),(16,32),(32,64),(64,128))]
            if tail:
                out[-1].update(text=r['first_visible'], finish=r['finish'],
                               cached=u['prompt_tokens_details']['cached_tokens'])
    if medium in ('longedit','widecheck'):
        for n in (384,1024,4096):
            if refs[f'edit{n}'] != refs[f'repeat{n}']:
                raise ValueError(f'Exact repeat changed output at {n}')
    if medium == 'anchorcross':
        if not refs['save'] == refs['return'] == refs['repeat']:
            raise ValueError('Answer changed across conversation switch')
    if tail:
        if baseline is not None:
            compare_fixed(baseline, out)
        for profile in ('full-', '16-'):
            group = [r for r in out if r['arm'].startswith(profile)]
            if len({r['experts'] for r in group}) != 1:
                raise ValueError('Unequal cache capacity')
        for label in labels:
            if sweep: break
            group = [r for r in out if r['arm']==label and r['case']!='warm']
            visible = [r['text'] for r in group if r['text'] is not None]
            print(label, 'visible', len(visible), '/', len(group), 'mean ms',
                  statistics.mean(visible) if visible else None,
                  'complete', sum(r['finish']=='stop' for r in group))
        (root/'verified.json').write_text(json.dumps(out,indent=2))
        print(f'PASS {len(out)} matching HTTP signatures and equal cache capacity')
        return
    (root/'verified.json').write_text(json.dumps(out,indent=2))
    print(f'PASS {len(out)}/{len(labels)*(4+len(long_cases(variant)))} HTTP, matching requests, content, finish, lengths, token and initial logit digests')
    for prefix in (('full','16') if variant=='standard' else labels):
        for case in ('conv','prose','struct',*long_cases(variant)):
            group=[r for r in out if r['arm'].startswith(prefix) and r['case']==case]
            print(prefix,case,'mean tok/s %.1f first %.1f ms wall %.1f ms peak %d MiB cache GB %s'%(
                *[statistics.mean(r[k] for r in group) for k in ('speed','first','wall')],
                max(r['peak'] for r in group),[r['cache_gb'] for r in group]))
