"""CPU arithmetic model of the byte-exact expert-budget plan; no CUDA/compiler."""
from dataclasses import dataclass, replace
from pathlib import Path
import re

HEADER = Path(__file__).resolve().parents[1] / 'engine/m5_expert_budget.h'


def constants():
    text = HEADER.read_text(encoding='utf8')
    values = {}
    for key, expression in re.findall(r'constexpr (?:uint64_t|int) (expert_budget_\w+) = ([^;]+);', text):
        factors = [part.strip() for part in expression.split('*')]
        value = 1
        for factor in factors:
            if factor in values:
                value *= values[factor]
            else:
                factor = factor.removesuffix('ull')
                assert factor.isdecimal(), factor
                value *= int(factor)
        values[key] = value
    return values


C = constants()
MIB = C['expert_budget_mib']
LIMIT = C['expert_budget_limit']
RESERVE = C['expert_budget_late']
RESIDENT_MARGIN = C['expert_budget_resident_margin']
READY_MARGIN = C['expert_budget_ready_margin']
REQUEST_MARGIN = C['expert_budget_request_margin']
MAX_LAYER = C['expert_budget_max_per_layer']
UINT64_MAX = (1 << 64) - 1
SLOT = 3203072
GROUP = 29 * SLOT


@dataclass(frozen=True)
class Input:
    total: int = 32607 * MIB
    used: int = 7939 * MIB
    cuda_total: int = 32607 * MIB
    cuda_free: int = 24 * 1024 * MIB
    driver_floor: int = 18220 * 10**6
    cuda_reserve: int = 2 * 10**9
    explicit_cap: int = UINT64_MAX
    slot: int = SLOT
    layers: int = 29
    minimum: int = 18
    maximum: int = 81


def plan(i):
    if (i.total <= 0 or i.used <= 0 or i.used > i.total or i.cuda_total <= 0 or i.cuda_free > i.cuda_total or
            i.layers <= 0 or i.slot <= 0 or i.slot > UINT64_MAX // i.layers or i.minimum <= 0 or i.maximum < i.minimum):
        return None
    limit = min(LIMIT, i.total)
    available = min(max(0, limit-i.used-RESERVE), max(0, i.total-i.used-i.driver_floor),
                    max(0, i.cuda_free-i.cuda_reserve), i.explicit_cap)
    layers = min(i.maximum, MAX_LAYER, available // (i.layers*i.slot))
    return layers if layers >= i.minimum else 0


def has_margin(total, used, limit, margin):
    return total > 0 and used > 0 and 0 < limit <= total and used <= limit and margin <= limit-used


def warm_rows(context,long_from,slots,normal_floor=1024,group=8):
    if long_from<=0 or context<=long_from or slots<=normal_floor or group<=0:
        return 0
    return min(context-1,1024)//group*group


def physical_default_floor():
    i=Input(total=16376*MIB,used=7942*MIB,cuda_total=16376*MIB,cuda_free=(16376-7942)*MIB,driver_floor=2600*10**6)
    per=plan(i)
    assert per==67 and per*29==1943
    assert i.total-i.used-i.driver_floor < min(i.total-i.used-RESERVE,i.cuda_free-i.cuda_reserve)
    predicted=i.used+per*GROUP
    assert has_margin(i.total,max(predicted,i.used),i.total,RESERVE)
    assert not has_margin(i.total,max(predicted,i.total-RESERVE+1),i.total,RESERVE)
    assert has_margin(i.total,i.total-RESIDENT_MARGIN,i.total,RESIDENT_MARGIN)
    assert not has_margin(i.total,i.total-RESIDENT_MARGIN+1,i.total,RESIDENT_MARGIN)
    used=i.total-i.driver_floor-67*GROUP
    assert plan(replace(i,used=used))==67 and plan(replace(i,used=used+1))==66
    assert all(warm_rows(32768,384,slots)==0 for slots in (522,896,1024))
    assert all(warm_rows(32768,384,slots)==1024 for slots in (1025,1943,2349))
    for context,long_from,expected in ((512,384,504),(256,384,0),(16,8,8),(16,16,0),(32768,0,0)):
        assert warm_rows(context,long_from,1943)==expected
    print(f'physical 16 GiB counterfactual: {per*29} slots, {per*GROUP/MIB:.4f} MiB, driver floor binds; normal warm floor cases passed')


def main():
    physical_default_floor()
    assert (MIB, LIMIT, RESERVE, READY_MARGIN, REQUEST_MARGIN, MAX_LAYER) == (1 << 20, 16 << 30, 1200 << 20, 384 << 20, 256 << 20, 81)
    base = Input()
    assert plan(base) == plan(replace(base, used=7944*MIB)) == 81
    assert plan(replace(base, explicit_cap=5912592385)) == 63
    assert plan(replace(base, maximum=68)) == 68
    for n in range(18, 82):
        expected = n - 1 if n > 18 else 0
        i = replace(base, used=MIB, explicit_cap=n*GROUP)
        assert plan(i) == n and plan(replace(i, explicit_cap=i.explicit_cap-1)) == expected
        i = replace(base, used=MIB, cuda_free=base.cuda_reserve+n*GROUP)
        assert plan(i) == n and plan(replace(i, cuda_free=i.cuda_free-1)) == expected
        i = replace(base, used=MIB, driver_floor=base.total-MIB-n*GROUP)
        assert plan(i) == n and plan(replace(i, driver_floor=i.driver_floor+1)) == expected
        i = replace(base, used=LIMIT-RESERVE-n*GROUP)
        assert plan(i) == n and plan(replace(i, used=i.used+1)) == expected
        assert has_margin(base.total, LIMIT-RESERVE, LIMIT, RESERVE)
        assert not has_margin(base.total, LIMIT-RESERVE+1, LIMIT, RESERVE)
    for bad in (replace(base, total=0), replace(base, used=0), replace(base, used=base.total+1), replace(base, cuda_total=0),
                replace(base, cuda_free=base.cuda_total+1), replace(base, slot=UINT64_MAX), replace(base, layers=0), replace(base, minimum=82)):
        assert plan(bad) is None
    assert not has_margin(base.total, 0, LIMIT, 0)
    assert has_margin(base.total, LIMIT-READY_MARGIN, LIMIT, READY_MARGIN)
    assert not has_margin(base.total, LIMIT-READY_MARGIN+1, LIMIT, READY_MARGIN)
    assert has_margin(base.total, LIMIT-REQUEST_MARGIN, LIMIT, REQUEST_MARGIN)
    assert not has_margin(base.total, LIMIT-REQUEST_MARGIN+1, LIMIT, REQUEST_MARGIN)
    assert plan(replace(base, used=14*1024*MIB)) == 0
    assert plan(replace(base, total=16000*MIB, cuda_total=16000*MIB, cuda_free=7000*MIB, driver_floor=1000*MIB)) < 81
    previous = MAX_LAYER
    for used in range(1, LIMIT//MIB+1):
        i = replace(base, used=used*MIB)
        per = plan(i)
        assert 0 <= per <= previous
        if per:
            assert i.used+per*GROUP+RESERVE <= LIMIT and per*GROUP <= i.cuda_free-i.cuda_reserve and per*GROUP <= i.total-i.used-i.driver_floor
        previous = per
    print('512 exact one-byte boundaries, 16384 monotonic usage points, invalid telemetry and runtime margins passed')
    for used in (7905, 7939, 7944, 8000, 8050, 8100, 8192, 8448, 8704, 9216, 10240, 11264, 12288, 14336):
        p = plan(replace(base, used=used*MIB))
        print(f'{used} MiB used before experts -> {29*p} slots, {29*p*SLOT} bytes')


if __name__ == '__main__':
    main()
