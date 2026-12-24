"""Simulation-trained inference for single growth curves (proposal 7).

One network reads a raw OD curve and returns:

* a posterior over (A, mu, lambda) as a mixture of full-covariance Gaussians
  in log space (neural posterior estimation, Papamakarios & Murray 2016),
* P(GOOD) for the pipeline's binary call,
* a failure family and the most likely simulator scenario,
* an out-of-distribution score: how far the curve's embedding sits from the
  training curves of the family it was assigned to.

Everything here is trained on ``synthetic_data``'s simulator only.  The
network learns the simulator, not the lab: see ``curve_inference/README.md``
for what that does and does not license.
"""
