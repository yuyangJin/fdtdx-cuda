"""Pulse and continuous phasors with time-dependent injection and optional field propagation."""
from pathlib import Path
import struct
import subprocess
import tempfile
from types import SimpleNamespace

from original_m import fdtdx, jax, jnp, np, root
from fdtdx.core.switch import OnOffSwitch
from fdtdx.config import SimulationConfig
from fdtdx.core.physics.curl import curl_E, curl_H, interpolate_fields
from fdtdx.objects.detectors.phasor import PhasorDetector


def check(n, z, steps, tmp, propagate=False, waves=1, mode="pulse", inverse=False, schedule="all"):
    shape = (n,n,7 if propagate else 2)
    seed = 84+n+z
    rng = np.random.default_rng(seed)
    # Zero inverse permittivity isolates the detector from curl updates.
    data = np.zeros((48,*shape),np.float32)
    data[24:36] = 1
    data[39:42] = 1
    data[:3] = rng.normal(size=data[:3].shape)
    if propagate:
        data[3:6] = rng.normal(size=data[3:6].shape)
        data[36:39] = rng.uniform(.25,1,size=data[36:39].shape)
    src = rng.normal(0,.125,(steps,3,n,n)).astype(np.float32)
    dt = float(np.float32(.99*400e-9/n/(299792458*np.sqrt(3))))
    omega = float(np.float32(2*np.pi*299792458/(550e-9 if z else 780e-9)))
    frequencies = np.array([omega],np.float32)
    if waves > 1:
        wavelengths = np.linspace(615.,650.,waves)
        frequencies = np.float32(2*np.pi)*np.float32(299792458/(wavelengths*1e-9))
        if waves == 5:
            frequencies = frequencies[[4,0,3,2,4]]
    detector = SimpleNamespace(_config=SimpleNamespace(time_step_duration=dt),
                               _angular_frequencies=jnp.asarray(frequencies), scaling_mode="pulse", dtype=jnp.complex64,
                               components=("Ex","Ey"), reduce_volume=True, inverse=False,
                               grid_slice=(slice(None),slice(None),slice(z,z+1)))

    active = np.ones(steps, dtype=bool)
    if mode == "continuous" or inverse or schedule != "all":
        config = SimulationConfig(resolution=400e-9/n, time=steps*dt, dtype=jnp.float32, courant_factor=.99)
        dt = config.time_step_duration
        switch = {
            "all": OnOffSwitch(),
            "window": OnOffSwitch(start_time=2*dt, end_time=10*dt, interval=2),
            "period": OnOffSwitch(period=2*dt, on_for_periods=3, end_after_periods=5, interval=3),
            "fixed": OnOffSwitch(fixed_on_time_steps=[-1,2,2,0], is_always_off=True),
            "off": OnOffSwitch(is_always_off=True),
        }[schedule]
        chars = tuple(fdtdx.WaveCharacter(wavelength=float(w)*1e-9)
                      for w in np.linspace(615.,650.,waves))
        detector = PhasorDetector(name="plane", wave_characters=chars, components=("Ex","Ey"),
                                  scaling_mode=mode, exact_interpolation=True, inverse=inverse, switch=switch,
                                  reduce_volume=True, partial_grid_shape=(n,n,1))
        detector = detector.place_on_grid(((0,n),(0,n),(z,z+1)),config,jax.random.PRNGKey(seed))
        active = np.asarray(detector._is_on_at_time_step_arr)
        assert active.shape == (steps,) and detector.num_time_steps_recorded == active.sum()
        frequencies = np.asarray(detector._angular_frequencies)


    @jax.jit
    def update(e, state, t):
        padded = jnp.pad(e, ((0,0),(1,1),(1,1),(0,0)), mode="wrap")
        padded = jnp.pad(padded, ((0,0),(0,0),(0,0),(1,1)))
        fields, h = interpolate_fields(padded,jnp.zeros_like(padded))
        return PhasorDetector.update(detector,t,fields,h,state,1.,1.)

    state = {"phasor": jnp.zeros((1,waves,2),jnp.complex64)}
    config = SimulationConfig(resolution=400e-9/n, time=1e-14, dtype=jnp.float32, courant_factor=.99)
    c = np.float32(config.courant_number)

    @jax.jit
    def advance(e, h, inv_eps, injection):
        pad = lambda f: jnp.pad(jnp.pad(f, ((0,0),(1,1),(1,1),(0,0)), mode="wrap"),
                                ((0,0),(0,0),(0,0),(1,1)))
        zero, one = jnp.zeros_like(data[:6]), jnp.ones_like(data[:6])
        dh, _ = curl_H(config,pad(h),zero,zero,one,zero,False)
        e = (e+(c*dh)*inv_eps).at[:,:,:,z].add(injection)
        de, _ = curl_E(config,pad(e),zero,zero,one,zero,False)
        return e, h-c*de

    e, h = data[:3].copy(), data[3:6].copy()
    expected = []
    for t in range(steps):
        if propagate:
            e,h = advance(e,h,data[36:39],src[t])
        else:
            e[:,:,:,z] += src[t]
        if active[t]:
            state = update(e,state,t)
        if t+1 in (1,3,steps):
            expected.append(np.asarray(state["phasor"][0]))
    ref = np.stack(expected)
    case, source, out = (tmp/name for name in ("case","source","out"))
    head = struct.pack("3i",*shape)
    case.write_bytes(head+data.tobytes())
    source.write_bytes(head+struct.pack("2i",steps,z)+src.tobytes()+bytes(src.nbytes))
    subprocess.run([root/"build/stepper_plane",case,source,out,str(z),str(dt),mode,str(int(inverse)),schedule,*map(str,frequencies)],check=True)
    actual = np.fromfile(out,np.complex64).reshape(ref.shape)
    d = np.abs(ref-actual)
    print(shape,z,seed,steps,waves,mode,inverse,schedule,"array_equal",np.array_equal(ref,actual),"max_abs",d.max(),
          "max_rel",(d/(np.abs(ref)+1e-30)).max(),"nonzero",np.count_nonzero(d))
    assert ref.tobytes() == actual.tobytes(), (ref,actual)


with tempfile.TemporaryDirectory() as folder:
    for side in (40,80,160):
        check(side,3,13,Path(folder),True,351,"continuous",False,"window")
        check(side,3,13,Path(folder),True,1,"continuous",True,"period")
        check(side,3,13,Path(folder),True,5,"pulse",False,"fixed")
        check(side,0,13,Path(folder),False,2,"continuous",False,"off")
    for side in (40,80,160):
        for waves in (1,5,351):
            check(side,3,11,Path(folder),True,waves,"continuous")
        check(side,1,13,Path(folder),False,2,"continuous",True)
        check(side,0,19,Path(folder),False,1,"pulse",True)
    for side in (40,80,160):
        for z, steps in ((0,19),(1,67)):
            check(side,z,steps,Path(folder))
        check(side,3,11,Path(folder),True)
    check(40,0,257,Path(folder))
    for side in (40,80,160):
        for waves in (2,5,351):
            check(side,3,11,Path(folder),True,waves)
    for side, threshold in ((80,64),(160,32)):
        for waves in (threshold-1,threshold,threshold+1):
            check(side,1,13,Path(folder),False,waves)
