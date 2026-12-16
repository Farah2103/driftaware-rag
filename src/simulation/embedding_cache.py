"""Cache mémoire par texte exact, limité à une campagne déterministe."""
import numpy as np
from collections import OrderedDict


class CachedEmbedder:
    def __init__(self,embedder,limit=20000):
        self.embedder=embedder
        self.limit=limit
        self.cache=OrderedDict()
    def __getattr__(self,key):
        return getattr(self.embedder,key)
    def encode_queries(self,texts):
        missing=list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            for t,v in zip(missing,self.embedder.encode_queries(missing)):
                self.cache[t]=v.copy()
        if not texts:
            return self.embedder.encode_queries([])
        result=np.ascontiguousarray([self.cache[t] for t in texts],dtype=np.float32)
        for t in texts:
            self.cache.move_to_end(t)
        while len(self.cache)>self.limit:
            self.cache.popitem(last=False)
        return result
