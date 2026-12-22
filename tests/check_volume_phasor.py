"""Complex spatial averages, including partial groups and padded rows."""
from pathlib import Path
import tempfile
from check_spatial_phasor import check

with tempfile.TemporaryDirectory() as folder:
    for shape,start,extent,mask,waves in [
        ((3,7,11),(0,0,0),(3,7,11),63,1),
        ((1,1,1),(0,0,0),(1,1,1),63,5),
        ((9,8,7),(2,1,3),(5,4,4),0x2a,5),
        ((13,6,9),(0,0,8),(13,6,1),0x38,2),
        ((17,5,19),(1,2,0),(16,1,19),0x15,7),
        ((40,40,7),(0,0,2),(40,40,1),63,351),
        ((80,80,7),(0,0,2),(80,80,1),3,64),
        ((160,160,2),(0,0,1),(160,160,1),63,3),
        ((40,40,17),(0,0,0),(40,40,17),0x34,5),
    ]:
        for exact,pulse,inverse,interval in ((True,True,False,1),(True,False,False,1),
                                              (False,False,True,2)):
            check(Path(folder),shape,start,extent,mask,waves,exact,pulse,inverse,interval,True)
    for n in (3,4,7,16,31,32,33,64,511,512,513,16384,16385,16386,65537):
        shape = (1,n,1)
        check(Path(folder),shape,(0,0,0),shape,63,3,True,False,False,1,True)
