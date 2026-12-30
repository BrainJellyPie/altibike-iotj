"""Tilt that remains when the wind of one half of the trips, corrected for its shrinkage, is taken out of the other half.   usage: deshrunk.py key"""
import os, sys, json, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(f'{ROOT}/exp/crossfit.py').read(); head = src[:src.index("i2 = np.minimum")]; exec(head)
Rl = json.load(open(f'{ROOT}/out/summary.json'))['regions'][k]['split_half']; a1, a2 = two(tw / Rl), two(tw); u = -dW / np.hypot(*dW); o = dict(city=k, dW=dW.tolist(), R=Rl, removed=a1, removed_plain=a2); json.dump(o, open(f'{ROOT}/out/desh_{k}.json', 'w')); print(k, 'left', round(float(np.array(a1['tilt']) @ u), 2), 'plain', round(float(np.array(a2['tilt']) @ u), 2), 'rms', round(a1['rms'], 1), flush=True)
