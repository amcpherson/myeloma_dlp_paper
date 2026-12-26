
import torch, pyro
import pyro.distributions as dist
import pyro.distributions.constraints as constraints
from pyro.infer import SVI, Trace_ELBO, infer_discrete
from pyro.infer.autoguide import AutoDelta, init_to_value
from pyro.infer import config_enumerate
from pyro.optim import Adam
from pyro.ops.indexing import Vindex
from pyro.poutine import trace
import tqdm


class HMM:
    def __init__(self, bin_bias, bin_sigma2):

        self.bin_bias = torch.tensor(bin_bias)
        self.bin_sigma2 = torch.tensor(bin_sigma2)

        self.K = 12
        self.n_bins = len(bin_bias)

        # Base mass for non-diagonal of transition prior
        self.alpha_base = 1.0

        # Diagonal mass for transition prior
        self.kappa = 1000.0

        # Scale between observed values and states
        self.ploidy_target = 1.
        self.ploidy_range = 0.4

    def model(self, y):
        # Linear relationship between state and variance with small offset
        sigma2_scale = pyro.sample("sigma2_scale", self.sigma2_scale_prior)
        sigma2_offset = pyro.sample("sigma2_offset", self.sigma2_offset_prior)

        # Allow small shifts in ploidy
        ploidy_adjust = pyro.sample("ploidy_adjust", dist.Beta(1., 1.))
        ploidy = pyro.deterministic("ploidy", ploidy_adjust * self.ploidy_range + self.ploidy_target - self.ploidy_range/2.)

        # Mean and variance of normal emission
        mean = self.locs[None, :] * self.bin_bias[:, None] * ploidy
        sigma2 = self.locs[None, :] * self.bin_sigma2[:, None] * sigma2_scale + sigma2_offset

        # Initial and transition probabilities
        init_probs = pyro.sample("init_probs", dist.Dirichlet(self.alpha_init))
        with pyro.plate("rows", self.K):
            trans = pyro.sample("trans", dist.Dirichlet(self.alpha_trans))

        hmm = dist.hmm.DiscreteHMM(
            (init_probs.clamp_min(1e-12)).log(),
            (trans.clamp_min(1e-12)).log(),
            dist.Normal(mean, torch.sqrt(sigma2)),
            duration=self.n_bins,
        )

        return pyro.sample("y", hmm, obs=y)

    def fit(self, y=None):
        y = torch.tensor(y)

        pyro.set_rng_seed(0)
        pyro.clear_param_store()

        # Prior over initial probabilities
        self.alpha_init = torch.ones(self.K)

        # Transition prior
        self.alpha_trans = torch.full((self.K, self.K), self.alpha_base)
        self.alpha_trans[range(self.K), range(self.K)] = self.alpha_base + self.kappa

        # Linear relationship between variance and state
        self.sigma2_scale_prior = dist.LogNormal(-1, 1)
        self.sigma2_offset_prior = dist.LogNormal(-7, 0.75)

        self.locs = torch.arange(self.K, dtype=torch.float)

        trans0 = (self.alpha_trans / self.alpha_trans.sum(-1, keepdim=True))
        guide = AutoDelta(self.model, init_loc_fn=init_to_value(values={
            "trans": trans0,
            "ploidy_adjust": torch.tensor(0.5),
        }))
        guide = AutoDelta(self.model)

        svi = SVI(self.model, guide, Adam({"lr": 0.05}), loss=Trace_ELBO())

        pbar = tqdm.tqdm(range(1, 1001))

        self.losses = []
        for step in pbar:
            loss = svi.step(y)
            self.losses.append(loss)
            pbar.set_description(f"nll = {loss:.3f}")

        # Extract MAP estimate
        post = guide.median({"y": y})
        self.init_probs_hat = post["init_probs"]          # (K,)
        self.trans_hat = post["trans"]                    # (K,K)
        self.sigma2_scale_hat = post["sigma2_scale"]      # scalar
        self.sigma2_offset_hat = post["sigma2_offset"]    # scalar
        self.ploidy_hat = post["ploidy_adjust"] * 0.5 + self.ploidy_target - 0.25  # scalar

    @config_enumerate
    def decode_model(self, y, init_probs, trans, sigma2_scale, sigma2_offset, ploidy):
        for t in pyro.markov(range(len(y))):
            if t == 0:
                z = pyro.sample(f"z{t}", dist.Categorical(init_probs))
            else:
                z = pyro.sample(f"z{t}", dist.Categorical(Vindex(trans)[z, :]))

            mean = self.locs[z] * self.bin_bias[t] * ploidy
            sigma2 = self.locs[z] * self.bin_sigma2[t] * sigma2_scale + sigma2_offset

            pyro.sample(f"y{t}", dist.Normal(mean, torch.sqrt(sigma2)), obs=y[t])

    def predict(self, y):
        y = torch.tensor(y)

        map_decoder = infer_discrete(
            self.decode_model,
            temperature=0,
            first_available_dim=-1,
        )

        tr = trace(map_decoder).get_trace(
            y,
            self.init_probs_hat,
            self.trans_hat,
            self.sigma2_scale_hat,
            self.sigma2_offset_hat,
            self.ploidy_hat,
        )

        z_hat = torch.tensor([tr.nodes[f"z{t}"]["value"] for t in range(len(y))])

        return z_hat


class HMM_Simple:
    def __init__(self):

        self.K = 12

        # Base mass for non-diagonal of transition prior
        self.alpha_base = 1.0

        # Diagonal mass for transition prior
        self.kappa = 50.0

        # Scale between observed values and states
        self.ploidy_target = 1.

    def model(self, y):
        # Continuous latents (learned by the autoguide / SVI)
        init_probs = pyro.sample("init_probs", dist.Dirichlet(self.alpha_init))

        sigma_scale = pyro.sample("sigma_scale", self.sigma_scale_prior)
        sigma_offset = pyro.sample("sigma_offset", self.sigma_offset_prior)
        sigma_0 = pyro.sample("sigma_0", self.sigma_0_prior) + 1e-12
        
        sigma = sigma_scale * self.locs + sigma_offset
        sigma[0] = sigma_0

        with pyro.plate("rows", self.K):
            trans = pyro.sample("trans", dist.Dirichlet(self.alpha_trans))

        ploidy_adjust = pyro.sample("ploidy_adjust", dist.Beta(1., 1.))
        ploidy = pyro.deterministic("ploidy", ploidy_adjust * 0.5 + self.ploidy_target - 0.25)

        hmm = dist.hmm.DiscreteHMM(
            (init_probs.clamp_min(1e-12)).log(),
            (trans.clamp_min(1e-12)).log(),
            dist.Normal(self.locs / ploidy, sigma),
            duration=len(y),
        )
        pyro.sample("y", hmm, obs=y)

    def fit(self, y):
        y = torch.tensor(y)

        pyro.set_rng_seed(0)
        pyro.clear_param_store()

        # Prior over initial probabilities
        self.alpha_init = torch.ones(self.K)

        # Transition prior
        self.alpha_trans = torch.full((self.K, self.K), self.alpha_base)
        self.alpha_trans[range(self.K), range(self.K)] = self.alpha_base + self.kappa

        # Linear relationship between stddev and mean except at 0
        self.sigma_scale_prior = dist.LogNormal(-1.5, 0.5)
        self.sigma_offset_prior = dist.LogNormal(-1.5, 0.5)
        self.sigma_0_prior = dist.Gamma(0.1, 1.)

        self.locs = torch.arange(self.K, dtype=torch.float)

        guide = AutoDelta(self.model)

        svi = SVI(self.model, guide, Adam({"lr": 0.05}), loss=Trace_ELBO())

        pbar = tqdm.tqdm(range(1, 1001))

        self.losses = []
        for step in pbar:
            loss = svi.step(y)
            self.losses.append(loss)
            pbar.set_description(f"nll = {loss:.3f}")

        # Extract MAP estimate
        post = guide.median({"y": y})
        self.init_probs_hat = post["init_probs"]     # (K,)
        self.trans_hat = post["trans"]          # (K,K)

        self.ploidy_hat = post["ploidy_adjust"] * 0.5 + self.ploidy_target - 0.25  # scalar
        self.sigma_hat = post["sigma_scale"] * self.locs + post["sigma_offset"]    # (K,)
        self.sigma_hat[0] = post["sigma_0"]

    @config_enumerate
    def decode_model(self, y, init_probs, trans, sigma, ploidy):
        y = torch.tensor(y)
        z = pyro.sample("z0", dist.Categorical(init_probs))
        pyro.sample("y0", dist.Normal(self.locs[z], sigma), obs=y[0])
        for t in pyro.markov(range(1, len(y))):
            z = pyro.sample(f"z{t}", dist.Categorical(Vindex(trans)[z, :]))
            pyro.sample(f"y{t}", dist.Normal(self.locs[z] / ploidy, sigma), obs=y[t])

    def predict(self, y):

        map_decoder = infer_discrete(
            lambda yy: self.decode_model(yy, self.init_probs_hat, self.trans_hat, self.sigma_hat, self.ploidy_hat),
            temperature=0,
            first_available_dim=-1,
        )
        tr = trace(map_decoder).get_trace(y)
        z_hat = torch.tensor([tr.nodes[f"z{t}"]["value"] for t in range(len(y))])

        return z_hat
