"""Standalone partition contract compatible with Polystat v0.1 DataSplit.xy."""
from dataclasses import dataclass
import pandas as pd

@dataclass
class DataPartitions:
    """Keep development, test and optional out-of-time samples with a shared predictor and response
    specification.

    Attributes
    ----------
    train : pandas.DataFrame
        Development rows used to estimate parameters and transformations.
    test : pandas.DataFrame | None, optional
        Separate observations reserved for evaluation or scoring.
    oot : pandas.DataFrame | None, optional
        Later out-of-time holdout excluded from model fitting.
    target : str | tuple, default='target'
        Response field or ordered pair of duration and event fields.
    id_cols : tuple, default=()
        Record identifiers excluded from the model predictors.
    time_col : str | None, optional
        Observation timestamp used for chronological ordering.
    exclude : tuple, default=()
        Columns to keep out of the predictor set, including post-decision information.
    """
    train:pd.DataFrame
    test:pd.DataFrame|None=None
    oot:pd.DataFrame|None=None
    target:str|tuple="target"
    id_cols:tuple=()
    time_col:str|None=None
    exclude:tuple=()
    def __post_init__(self):
        """Validate split schemas and separation of target, identifier and predictor roles."""
        self.target=(self.target,) if isinstance(self.target,str) else tuple(self.target)
        if not self.target or not set(self.target).issubset(self.train): raise ValueError("Train targets required.")
        blocked=set(self.target)|set(self.id_cols)|set(self.exclude)|({self.time_col} if self.time_col else set())
        self.features=[c for c in self.train if c not in blocked]
        if not self.features: raise ValueError("No predictors.")
        for role in ("train","test","oot"):
            f=getattr(self,role)
            if f is None: continue
            if f.empty or not f.columns.is_unique or not set(self.features).issubset(f) or not set(self.id_cols).issubset(f): raise ValueError(f"{role}: invalid schema.")
            labels=set(self.target)&set(f)
            if labels and (labels!=set(self.target) or f[list(self.target)].isna().any().any()): raise ValueError(f"{role}: partial or missing targets.")
            if self.time_col and (self.time_col not in f or f[self.time_col].isna().any()): raise ValueError(f"{role}: missing dates.")
            setattr(self,role,f.copy())
        if self.time_col and self.oot is not None:
            last=max(f[self.time_col].max() for f in (self.train,self.test) if f is not None)
            if self.oot[self.time_col].min()<=last: raise ValueError("OOT must strictly follow train and test.")
    def xy(self,role="train"):
        """Extract predictors and the available response for the named partition in the stored row
        order.

        Parameters
        ----------
        role : str, default='train'
            Name of the partition to access.

        Returns
        -------
        tuple
            Predictor table excluding structural keys and target columns, paired with the
            corresponding response.
        """
        if role not in ("train","test","oot"): raise ValueError("Unknown partition.")
        f=getattr(self,role)
        if f is None: raise ValueError(f"{role} unavailable.")
        y=f[self.target[0]].copy() if len(self.target)==1 and self.target[0] in f else (f[list(self.target)].copy() if set(self.target).issubset(f) else None)
        return f[self.features].copy(),y
    @classmethod
    def from_csv(cls,train,test=None,oot=None,**kwargs):
        """Read the supplied CSV partitions and construct a validated split with the requested field
        mappings.

        Parameters
        ----------
        train : str or Path
            Local CSV for the corresponding training, test or out-of-time partition.
        test : str or Path, optional
            Local CSV for the corresponding training, test or out-of-time partition.
        oot : str or Path, optional
            Local CSV for the corresponding training, test or out-of-time partition.
        **kwargs : dict
            Partition metadata such as target names, identifier fields, timestamp and exclusions.

        Returns
        -------
        DataPartitions
            Loaded, checked partitions with common response and identifier roles.
        """
        return cls(pd.read_csv(train),pd.read_csv(test) if test is not None else None,pd.read_csv(oot) if oot is not None else None,**kwargs)
