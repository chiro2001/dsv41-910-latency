import unittest

from post_packet import make_header, check_header, verify
from flat_pairs import parent, control_for


class TestRowPacket(unittest.TestCase):
    def test_wire(self):
        for build in range(2476, 2482):
            self.assertEqual(verify(build), (252, 60, 7680, 1536))
        with self.assertRaises(ValueError):
            verify(2476, fence=False)

    def test_corruption(self):
        for lane in range(6):
            for peer in range(8):
                data = make_header(lane, peer, 23)
                check_header(data, lane, peer, 23)
                for field in range(8):
                    wrong = list(data)
                    wrong[field] ^= 1
                    with self.assertRaises(ValueError):
                        check_header(wrong, lane, peer, 23)
                with self.assertRaises(ValueError):
                    check_header(data, lane, peer, 25)

    def test_direction(self):
        self.assertEqual(parent(2482), 2397)
        for i in range(3):
            self.assertEqual(control_for(2482, 2479+i), 2476+i)
