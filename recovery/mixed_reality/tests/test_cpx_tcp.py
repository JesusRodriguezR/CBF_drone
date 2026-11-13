import struct
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'PimientoAR/Content/Python'))
from cpx_tcp import PacketDecoder


class TCPFraming(unittest.TestCase):
    def test_combined_clock_and_image_packets_are_all_delivered(self):
        packets=[(b'\x63\x0e',b'CS01'+bytes(24)),(b'\x63\x06',bytes(4088)),(b'\x63\x06',b'last')]
        stream=b''.join(struct.pack('<H',len(p))+h+p for h,p in packets)
        for size in (1,3,1024,65536):
            decoder=PacketDecoder();actual=[]
            for start in range(0,len(stream),size): actual.extend(decoder.feed(stream[start:start+size]))
            self.assertEqual(actual,packets)
            self.assertEqual(len(decoder.buffer),0)

    def test_oversized_packet_is_rejected(self):
        with self.assertRaises(ValueError): PacketDecoder().feed(struct.pack('<H',6000)+b'xx')
