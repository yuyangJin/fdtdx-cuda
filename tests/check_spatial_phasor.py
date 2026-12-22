"""Check spatial complex fields against placed upstream detectors."""
from pathlib import Path
import struct
import subprocess
import tempfile

from original_m import fdtdx, jax, jnp, np, root
from check_field_probe import align, pad, curl_E, curl_H
from fdtdx.core.switch import OnOffSwitch


def check(tmp, shape, start, extent, mask, waves, exact, pulse, inverse, interval, reduce=False):
    steps = 7
    seed = 89 + sum(shape) + mask
    rng = np.random.default_rng(seed)
    data = np.zeros((48,*shape), np.float32)
    data[:6] = rng.normal(size=data[:6].shape)
    data[24:42] = 1
    if exact:
        data[36:42] = rng.uniform(.25,1,size=data[36:42].shape)
    else:
        data[36:39,:,:,::2] = .25
    cfg = fdtdx.SimulationConfig(resolution=5e-9,time=7*.99*5e-9/(299792458*np.sqrt(3)),
                                 dtype=jnp.float32,courant_factor=.99)
    assert cfg.time_steps_total == steps
    names = ("Ex","Ey","Ez","Hx","Hy","Hz")
    detector = fdtdx.PhasorDetector(
        name="box", partial_grid_shape=extent, exact_interpolation=exact,
        wave_characters=tuple(fdtdx.WaveCharacter(wavelength=float(w)*1e-9)
                              for w in np.linspace(585.,760.,waves)),
        components=tuple(name for i,name in enumerate(names) if mask & (1<<i)),
        switch=OnOffSwitch(interval=interval), scaling_mode="pulse" if pulse else "continuous",
        inverse=inverse, reduce_volume=reduce)
    bounds = tuple((a,a+b) for a,b in zip(start,extent))
    detector = detector.place_on_grid(bounds,cfg,jax.random.PRNGKey(seed))
    state = detector.init_state()
    active = np.asarray(detector._is_on_at_time_step_arr)

    @jax.jit
    def update(t,e,h,state):
        return detector.update(t,e,h,state,1.,1.)

    c = np.float32(cfg.courant_number)
    e, h = jnp.asarray(data[:3]), jnp.asarray(data[3:6])
    zero, one = jnp.zeros_like(data[:6]), jnp.ones_like(data[:6])
    results = []
    for t in range(steps):
        prev = h
        dh, _ = curl_H(cfg,pad(h),zero,zero,one,zero,False)
        e = e+(c*dh)*data[36:39]
        de, _ = curl_E(cfg,pad(e),zero,zero,one,zero,False)
        h = h-(c*de)*data[39:42]
        if active[t]:
            ex, hx = align(e,h,prev) if exact else (e,h)
            state = update(t,ex,hx,state)
        if t+1 in (1,3,steps):
            results.append(np.asarray(state["phasor"][0]))
    ref = np.stack(results)
    case, out = tmp/"case",tmp/"result"
    case.write_bytes(struct.pack("3i",*shape)+data.tobytes())
    args = (*start,*extent,mask,int(exact),int(reduce),steps,interval,int(pulse),int(inverse),
            cfg.time_step_duration,waves,*np.asarray(detector._angular_frequencies))
    subprocess.run([root/"build/spatial_phasor",case,out],check=True,
                   input=" ".join(map(str,args)),text=True)
    actual = np.fromfile(out,np.complex64).reshape(ref.shape)
    diff = np.abs(actual-ref)
    print(shape,start,extent,mask,waves,exact,pulse,inverse,interval,reduce,ref.size,
          "array_equal",np.array_equal(ref,actual),"max_abs",diff.max(),
          "max_rel",(diff/(np.abs(ref)+1e-30)).max(),"nonzero",np.count_nonzero(diff))
    assert ref.tobytes() == actual.tobytes(), (ref.flat[:5],actual.flat[:5])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        for shape,start,extent,mask,waves in [
            ((3,7,11),(0,0,0),(3,7,11),63,1),
            ((1,1,1),(0,0,0),(1,1,1),63,3),
            ((9,8,7),(2,1,3),(5,4,4),0x2a,5),
            ((13,6,9),(0,0,8),(13,6,1),0x38,2),
            ((5,5,5),(4,4,4),(1,1,1),4,351),
            ((17,5,19),(1,2,0),(16,1,19),0x15,7),
            ((40,40,17),(0,0,8),(40,40,1),63,5),
            ((80,80,7),(0,0,2),(80,80,1),3,64),
        ]:
            for exact,pulse,inverse,interval in ((True,True,False,1),(True,False,False,1),
                                                  (False,False,True,2)):
                check(Path(folder),shape,start,extent,mask,waves,exact,pulse,inverse,interval)
