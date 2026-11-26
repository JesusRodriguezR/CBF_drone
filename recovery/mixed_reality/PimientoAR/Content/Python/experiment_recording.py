"""Versioned experiment records. All local timestamps use monotonic seconds.

GAP source events are mapped EOF times, not claimed exposure-midpoint times.
Missing perception/control/geometry values remain null rather than fabricated.
"""
from dataclasses import dataclass, asdict
import csv
import json
from pathlib import Path
import time

import cv2


@dataclass
class Observation:
    frame_id: int
    capture_time_s: float
    receive_time_s: float
    completion_time_s: float
    object_id: str | None
    relative_position_m: list | None
    distance_m: float | None
    covariance_m2: list | None
    valid: bool
    confidence: float | None
    clock_domain: str = 'laptop_monotonic'
    timestamp_event: str = 'mapped_gap_end_of_readout'

    def to_dict(self):
        if self.completion_time_s < self.receive_time_s:
            raise ValueError('Completion precedes receipt')
        if self.valid and (self.distance_m is None or self.relative_position_m is None):
            raise ValueError('Valid observation requires position and distance')
        return asdict(self)


class ExperimentRecorder:
    def __init__(self, directory, config, condition):
        self.path = Path(directory).resolve()
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path/'images').mkdir()
        (self.path/'manifest.json').write_text(json.dumps({
            'schema_version':1,'clock_domain':'laptop_monotonic',
            'started_monotonic_s':time.monotonic(),'condition':condition,'config':config,
            'camera_timestamp_event':'mapped_gap_end_of_readout',
            'exposure_midpoint_offset_measured':False,
            'wire_ground_truth_available':False,
            'perception_implemented':False,'controller_commands_available':False,
        },indent=2))
        self.stream = (self.path/'frames.jsonl').open('w',buffering=1)
        self.timing_file = (self.path/'timing.csv').open('w',newline='',buffering=1)
        self.timing = csv.DictWriter(self.timing_file,fieldnames=[
            'frame_id','source_time_s','receive_time_s','render_request_time_s',
            'composite_completion_time_s','interarrival_s','source_to_receive_s',
            'receive_to_request_s','render_roundtrip_s','source_to_composite_s',
            'clock_domain','source_event'])
        self.timing.writeheader()
        self.last_received = None

    def record(self, seq, background, rgba, request, received, requested, completed):
        name = '%09d.png' % seq
        rgb = rgba[:,:,:3][:,:,::-1]
        alpha = rgba[:,:,3:4].astype('float32')/255.
        composite = (rgb*alpha + background*(1-alpha)).clip(0,255).astype('uint8')
        if not cv2.imwrite(str(self.path/'images'/name),composite):
            raise IOError('Could not write experiment image')
        record = {'schema_version':1,'frame_id':seq,'image':'images/'+name,
                  'clock_domain':'laptop_monotonic','receive_time_s':received,
                  'render_request_time_s':requested,'composite_completion_time_s':completed,
                  'source_time_s':request.get('source_time_s'),
                  'source_event':'mapped_gap_end_of_readout','scene_and_camera':request,
                  'wire_ground_truth':None,'perception':None,
                  'nominal_command':None,'filtered_command':None}
        self.stream.write(json.dumps(record,allow_nan=False)+'\n')
        source=request.get('source_time_s')
        self.timing.writerow({
            'frame_id':seq,'source_time_s':source,'receive_time_s':received,
            'render_request_time_s':requested,'composite_completion_time_s':completed,
            'interarrival_s':None if self.last_received is None else received-self.last_received,
            'source_to_receive_s':None if source is None else received-source,
            'receive_to_request_s':requested-received,'render_roundtrip_s':completed-requested,
            'source_to_composite_s':None if source is None else completed-source,
            'clock_domain':'laptop_monotonic','source_event':'mapped_gap_end_of_readout'})
        self.last_received=received

    def close(self):
        self.stream.close()
        self.timing_file.close()
