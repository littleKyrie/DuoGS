"""Byte-bounded, read-only V1 trajectory cache. Cache misses always verify bytes."""
from collections import OrderedDict
import time

from DualRep_Dual.joints.joint_trajectory import FrozenJointTrajectory


class FrameCache:
    def __init__(self,budget,refs):
        if type(budget)is not int or budget<=0:
            raise ValueError("Require positive byte budget")
        self.budget,self.refs=budget,set(refs)
        self.items=OrderedDict()
        self.used=self.peak=self.reads=self.hits=0
        self.read_seconds=0.

    def get(self,key):
        if key not in self.items:
            self.reads+=1
            return None
        self.hits+=1
        self.items.move_to_end(key)
        return self.items[key][0]

    def put(self,key,val):
        size=sum(t.numel()*t.element_size() for t in val.state().values())
        if size>self.budget:
            return val
        if key in self.items:
            self.used-=self.items.pop(key)[1]
        while self.used+size>self.budget:
            victim=next((k for k in self.items if k not in self.refs),None)
            if victim is None:
                if key not in self.refs:
                    return val
                victim=next(iter(self.items))
            self.used-=self.items.pop(victim)[1]
        self.items[key]=(val,size)
        self.used+=size
        self.peak=max(self.peak,self.used)
        return val


class CachedTrajectory(FrozenJointTrajectory):
    def __init__(self,directory,budget,reference_stride=1):
        super().__init__(directory,0)
        if type(reference_stride)is not int or reference_stride<=0:
            raise ValueError("Invalid reference frame stride")
        self.cache=FrameCache(budget,self.frames[::reference_stride]+[self.frames[-1]])

    def frame(self,frame):
        cache=getattr(self,"cache",None)
        t=time.perf_counter()
        reads=getattr(cache,"reads",None)
        value=super().frame(frame)
        if reads is not None and self.cache.reads!=reads:
            self.cache.read_seconds+=time.perf_counter()-t
        return value
