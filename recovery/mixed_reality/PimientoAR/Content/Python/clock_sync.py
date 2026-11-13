"""Measured affine clock mappings from timestamped round trips.

Four-timestamp exchanges use NTP's midpoint/processing-delay equations.
An echo with one remote timestamp uses Cristian's midpoint estimate and keeps
the whole round trip in its uncertainty. No one-way arrival-time fallback.
All times are seconds, except explicitly named wire counters/tokens.
"""
from collections import deque
import math
import socket
import struct
import threading
import time

import numpy as np


class ClockMapping:
    def __init__(self, max_uncertainty=.020, max_age=5., precision=1e-6):
        self.max_uncertainty = max_uncertainty
        self.max_age = max_age
        self.precision = precision
        self.lock = threading.RLock()
        self.samples = deque(maxlen=600)
        self.generation = 0

    def reset(self):
        with self.lock:
            self.samples.clear()
            self.generation += 1

    def add(self, host_send, remote_receive, remote_send, host_receive):
        if not all(math.isfinite(v) for v in (host_send,remote_receive,remote_send,host_receive)):
            return False
        elapsed = host_receive-host_send
        processing = remote_send-remote_receive
        rtt = elapsed-processing
        if elapsed < 0 or processing < 0 or rtt < -2*self.precision or elapsed > 2.:
            return False
        sample = ((remote_receive+remote_send)/2, (host_send+host_receive)/2,
                  max(0.,rtt), host_receive)
        with self.lock:
            self.samples.append(sample)
            while self.samples and host_receive-self.samples[0][3] > 120.:
                self.samples.popleft()
        return True

    def _fit(self, now):
        if len(self.samples) < 4 or now-self.samples[-1][3] > self.max_age:
            return None
        # Prefer the least-queued observation in each one-second interval.
        buckets = {}
        minimum = min(s[2] for s in self.samples)
        for sample in self.samples:
            if sample[2] > minimum*1.5 + .001:
                continue
            key = int(sample[3])
            if key not in buckets or sample[2] < buckets[key][2]:
                buckets[key] = sample
        chosen = list(buckets.values())
        if not chosen:
            return None
        reference = min(chosen,key=lambda s:s[2])
        x0,y0 = reference[:2]
        slope = 1.
        span = max(s[0] for s in chosen)-min(s[0] for s in chosen)
        if len(chosen) >= 6 and span >= 10.:
            x = np.array([s[0]-x0 for s in chosen])
            y = np.array([s[1]-y0 for s in chosen])
            weights = 1/np.square([max(s[2]/2,self.precision) for s in chosen])
            matrix = np.column_stack((x,np.ones(len(x))))
            slope,intercept = np.linalg.lstsq(matrix*np.sqrt(weights[:,None]),y*np.sqrt(weights),rcond=None)[0]
            if not .998 <= slope <= 1.002:
                return None
            y0 += intercept
        # Keep path asymmetry in the bound rather than reporting fit residual
        # alone as synchronization accuracy. Conservatively allow 2000 ppm
        # between probes (also the accepted device rate range).
        bound = max(abs(y0+slope*(s[0]-x0)-s[1])+s[2]/2 for s in chosen)
        bound += self.precision + max(0.,now-self.samples[-1][3])*.002
        if bound > self.max_uncertainty:
            return None
        return x0,y0,slope,bound

    def map(self, remote, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            fit = self._fit(now)
            if fit is None:
                return None
            x0,y0,slope,bound = fit
            # Clock drift remains uncertain outside the sampled interval.
            extrapolation = min(abs(remote-s[0]) for s in self.samples)
            bound += extrapolation*.002
            if bound > self.max_uncertainty:
                return None
            return y0+slope*(remote-x0),bound

    def status(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            fit = self._fit(now)
            return {'locked':fit is not None,'samples':len(self.samples),'generation':self.generation,
                    'uncertainty_ms':None if fit is None else fit[3]*1000,
                    'drift_ppm':None if fit is None else (fit[2]-1)*1e6}

    def remote_time(self, host, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            fit = self._fit(now)
            if fit is None:
                return None
            x0,y0,slope,bound = fit
            remote = x0+(host-y0)/slope
            bound += min(abs(remote-s[0]) for s in self.samples)*.002
            return (remote,bound) if bound <= self.max_uncertainty else None


class NatNetClock:
    def __init__(self, config, frequency, max_uncertainty=.020):
        self.config,self.frequency = config,frequency
        self.mapping = ClockMapping(max_uncertainty,precision=1/frequency)
        self.previous_remote = None
        self.stop = threading.Event()
        self.socket = socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.socket.bind((config['interface'],0))
        self.socket.settimeout(.25)
        self.thread = threading.Thread(target=self._run,daemon=True)
        self.thread.start()

    def _run(self):
        endpoint = (self.config['server'],self.config['command_port'])
        while not self.stop.is_set():
            token = time.monotonic_ns()
            self.socket.sendto(struct.pack('<HHQ',12,8,token),endpoint)
            deadline = time.monotonic()+.25
            while time.monotonic() < deadline and not self.stop.is_set():
                try:
                    data,sender = self.socket.recvfrom(2048)
                    received = time.monotonic_ns()
                except socket.timeout:
                    break
                except OSError:
                    return
                if sender != endpoint or len(data) != 20:
                    continue
                message,length,echoed,remote = struct.unpack('<HHQQ',data)
                if message == 13 and length == 16 and echoed == token:
                    if self.previous_remote is not None and remote < self.previous_remote:
                        self.mapping.reset()
                    self.previous_remote = remote
                    value = remote/self.frequency
                    # NatNet echoes one host timestamp, not separate RX/TX times.
                    self.mapping.add(token/1e9,value,value,received/1e9)
                    break
            self.stop.wait(.05 if self.mapping.status()['samples'] < 20 else .5)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=.5)
        self.socket.close()


class GapClock:
    MAGIC = b'CS01'
    RESPONSE = struct.Struct('<4sQIIII')

    def __init__(self, cpx, max_uncertainty=.020, start=True):
        self.cpx = cpx
        self.mapping = ClockMapping(max_uncertainty,precision=32e-6)
        self.lock = threading.RLock()
        self.pending = None
        self.reference_ticks = None
        self.exposure_us = self.sensor_period_us = None
        self.stop = threading.Event()
        self.cpx.add_callback(self._packet)
        self.thread = threading.Thread(target=self._run,daemon=True) if start else None
        if self.thread: self.thread.start()

    def _packet(self, packet):
        received = time.monotonic_ns()
        if int(packet.header.function)!=14 or int(packet.header.source)!=4 or int(packet.header.destination)!=3:
            return
        if len(packet.payload)!=self.RESPONSE.size:
            return
        magic,token,t2,t3,exposure,period = self.RESPONSE.unpack(packet.payload)
        with self.lock:
            if magic!=self.MAGIC or self.pending!=token:
                return
            self.pending = None
            if self.reference_ticks is None:
                extended = t2
            else:
                delta = (t2-(self.reference_ticks & 0xffffffff)) & 0xffffffff
                if delta >= 0x80000000:
                    self.mapping.reset() # reboot/backward device time; relock before use
                    extended = t2
                else:
                    extended = self.reference_ticks+delta
            processing = (t3-t2) & 0xffffffff
            if processing > 1000000:
                return
            self.reference_ticks = extended+processing
            self.exposure_us,self.sensor_period_us = exposure,period
            self.mapping.add(token/1e9,extended/1e6,(extended+processing)/1e6,received/1e9)

    def _run(self):
        from aideck_cpx_streamer.cpx.cpx import CPXHeader,CPXTarget,CPXFunction
        header = CPXHeader(destination=CPXTarget.GAP,function=CPXFunction.TEST)
        while not self.stop.is_set():
            # One outstanding request; ignore old/out-of-order replies.
            with self.lock:
                waiting = self.pending is not None and time.monotonic_ns()-self.pending < 1000000000
            if waiting:
                self.stop.wait(.02)
                continue
            token = time.monotonic_ns()
            with self.lock:
                self.pending = token
            try:
                self.cpx.send(header,struct.pack('<4sQ',self.MAGIC,token))
            except OSError:
                pass
            self.stop.wait(.25)

    def frame_time(self, raw_us, now=None):
        with self.lock:
            if self.reference_ticks is None:
                return None
            delta = ((int(raw_us)-(self.reference_ticks&0xffffffff)+0x80000000)&0xffffffff)-0x80000000
            ticks = self.reference_ticks+delta
            return self.mapping.map(ticks/1e6,now)

    def close(self):
        self.stop.set()
        if self.thread: self.thread.join(timeout=.6)
