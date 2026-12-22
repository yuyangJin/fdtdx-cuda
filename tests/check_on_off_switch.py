"""Compare valid and conflicting schedules with unmodified fdtdx."""
from itertools import product
import subprocess

from original_m import root
from fdtdx.core.switch import OnOffSwitch

inputs, expected = [], []
steps, dt = 23, 1.372168761e-17


def compare(values, interval=1, off=False, fixed=None):
    keys = ("start_time", "start_after_periods", "end_time", "end_after_periods",
            "on_for_time", "on_for_periods", "period")
    args = dict(zip(keys,values))
    switch = OnOffSwitch(**args, interval=interval, is_always_off=off, fixed_on_time_steps=fixed)
    try:
        result = switch.calculate_on_list(steps,dt)
    except Exception as exc:
        if type(exc) not in (Exception, IndexError, ZeroDivisionError):
            raise
        expected.append("error")
    else:
        expected.append("".join(str(int(v)) for v in result))
    indices = [-1] if fixed is None else [len(fixed), *fixed]
    inputs.append(" ".join(str(x) if x is not None else "-" for x in
                           (steps,dt,interval,int(off),*indices,*values)))


for fields in product((None,2*dt), (None,1.5), (None,18*dt), (None,7.25),
                      (None,9*dt), (None,2.5), (None,2*dt)):
    for interval in (0,1,3,-4):
        compare(fields,interval)
    compare(fields,0,True)
    for indices in ([],[-1,0,7,7],[steps],[-steps],[-steps-1]):
        compare(fields,0,True,indices)
actual = subprocess.check_output([root/"build/on_off_switch"],text=True,
                                 input="\n".join(inputs)+"\n").splitlines()
assert len(expected) == len(actual)
for args, ref, value in zip(inputs,expected,actual):
    assert ref == value, (args,ref,value)
print("cases",len(actual),"invalid",actual.count("error"),"mismatches",0)
