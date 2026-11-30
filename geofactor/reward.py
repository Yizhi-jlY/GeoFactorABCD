"""Reward for future GRPO rollout trainer. GT used only in training evaluator, not prompts."""
import numpy as np
def reward(relative_errors,matched_fraction,independent_residual,spent,budget,valid,
           improvement=0.,weights=(1.,.5,.1,.05,.2)):
    if not valid: return -2.
    a,b,c,d,e=weights
    err=np.minimum(np.asarray(relative_errors,float),2.)
    return float(-a*(err.mean() if len(err) else 2.)-b*(1-matched_fraction)
                 -c*np.log1p(max(0.,independent_residual))-d*spent/max(budget,1)+e*improvement)
