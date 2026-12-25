SHAPES={'qa':(5120,1792),'qb':(1280,16384),'qb1':(1280,32768),
        'gate':(5120,2304),'down':(1152,5120),'gate1':(5120,4608),'down1':(2304,5120)}
SPECS={
    'qa':['24x256','24x512','24x256x2','24x640','48x512','24x512-blocked','24x256-kn'],
    'qb':['48x128','48x160','72x256','96x256','96x320','96x320x2','96x256-blocked','96x256-kn','144x320','192x640'],
    'qb1':['96x128','96x160','144x256','192x256','192x320','192x320x2','288x320','384x640'],
    'gate':['24x256','24x512','24x640','24x512-blocked','48x512'],
    'down':['24x128','24x192','24x256','48x192','48x384','48x384-blocked'],
    'gate1':['24x256','48x256','48x512','48x640'],
    'down1':['24x128','24x192','24x256','48x256','48x384']}


if __name__=='__main__':
    import torch
    from . import Tile
    torch.set_num_threads(2)
    total=0
    for key,v in tuple(SHAPES.items()):
        for s in SPECS[key]:
            tile=Tile.parse(s)
            try:tile.widths(*v)
            except AssertionError:
                print('skip incompatible',key,s)
                continue
            total+=tile.cpu_test(*v)
    print('checked',total,'subtiles')
