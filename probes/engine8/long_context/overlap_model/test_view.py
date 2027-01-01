from unittest import TestCase
from .view import render
from .calibrate import summary
import json


class Dashboard(TestCase):
    def test_nested_model(self):
        body=render()
        tables=json.loads(body.split('const data=',1)[1].split(';',1)[0])
        self.assertEqual(len(tables),26)
        for n,l,mode,direction,pairs,windows,serial,ideal,net,balance in summary():
            if mode=='front':continue
            direct=int(direction=='forward' and mode!='one')
            record=tables[f'{l//1024}/{mode}/{direct}']
            self.assertEqual((record['run'],record['pairs'],record['count']),(n,pairs,windows))
            self.assertAlmostEqual(record['serial']/1e6,serial,places=5)
            self.assertAlmostEqual(record['ideal']/1e6,ideal,places=5)
            self.assertAlmostEqual(.5*record['ideal']/windows,balance,places=3)
            self.assertAlmostEqual((.5*record['ideal']-windows*50)/1e6,net,places=5)
