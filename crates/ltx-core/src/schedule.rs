//! Flow-matching sigma schedules of the LTX-2.5 pipelines (diffusers
//! `pipelines/ltx2/utils.py` + `FlowMatchEulerDiscreteScheduler`).
//!
//! The released recipe is the distilled one: eight fixed sigmas, no shift,
//! guidance off. The scheduler appends a terminal 0, the DiT is fed
//! `timestep = σ · 1000`, and every step is Euler on the velocity:
//! `x ← x + (σ' − σ)·v`, with `x0 = x − σ·v` (the opposite sign of h3-rs).

use crate::{Error, Result};

/// `DISTILLED_SIGMA_VALUES`: the distilled model's 8-step ladder.
pub const DISTILLED: [f32; 8] = [
    1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875,
];

/// `STAGE_2_DISTILLED_SIGMA_VALUES`: the two-stage recipe's refinement tail
/// (after the ×2 latent upsample).
pub const STAGE_2: [f32; 3] = [0.909375, 0.725, 0.421875];

/// `TEMPORAL_ROUND_DISTILLED_SIGMA_VALUES`: the distilled ladder from its
/// fifth sigma on.
pub const TEMPORAL_ROUND: [f32; 4] = [0.975, 0.909375, 0.725, 0.421875];

/// The DiT's timestep scale (`timestep_scale_multiplier`).
pub const TIMESTEP_SCALE: f32 = 1000.0;

/// A sigma ladder with its terminal 0: step `i` goes from `sigmas[i]` to
/// `sigmas[i + 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Schedule {
    pub sigmas: Vec<f32>,
}

impl Schedule {
    /// The scheduler's ladder for explicit sigmas (`use_dynamic_shifting`
    /// off and `shift` 1 in LTX-2.5's scheduler config, so they are used as
    /// given) plus the terminal 0.
    pub fn from_sigmas(sigmas: &[f32]) -> Result<Self> {
        if sigmas.is_empty() {
            return Err(Error::Config("empty sigma schedule".into()));
        }
        if sigmas.windows(2).any(|w| w[1] >= w[0])
            || sigmas.iter().any(|s| !(0.0..=1.0).contains(s))
        {
            return Err(Error::Config(format!(
                "sigmas must decrease within [0, 1]: {sigmas:?}"
            )));
        }
        let mut s = sigmas.to_vec();
        s.push(0.0);
        Ok(Self { sigmas: s })
    }

    pub fn distilled() -> Self {
        Self::from_sigmas(&DISTILLED).expect("constant ladder")
    }

    /// Same endpoint-preserving subsample as fastvideo-ots _sigmas.
    /// Ties round to the even index, as in Python's round.
    pub fn distilled_steps(n: usize) -> Result<Self> {
        if !(1..=DISTILLED.len()).contains(&n) {
            return Err(Error::Config("distilled steps must be 1..=8".into()));
        }
        let last = (DISTILLED.len() - 1) as f64;
        let intervals = (n - 1).max(1) as f64;
        let sigmas: Vec<_> = (0..n)
            .map(|i| DISTILLED[(i as f64 * last / intervals).round_ties_even() as usize])
            .collect();
        Self::from_sigmas(&sigmas)
    }

    /// The pipelines' default without explicit sigmas:
    /// `np.linspace(1.0, 1 / n, n)`, unshifted (the released scheduler
    /// config).
    pub fn linear(n: usize) -> Result<Self> {
        if n == 0 {
            return Err(Error::Config("zero steps".into()));
        }
        Self::from_sigmas(&linspace_sigmas(n))
    }

    /// The full (SFT / dev) transformer's ladder, `transformer_full/`: `n`
    /// steps of `np.linspace(1.0, 1 / n, n)` through the scheduler the model
    /// card builds for it ([`FULL_SHIFT`]: dynamic exponential shifting with
    /// `μ = calculate_shift(tokens, …)` and a stretch to terminal 0.1), for
    /// `tokens` packed video tokens (appended keyframe tokens included, as
    /// `latents.shape[1]`). Bit-exact with diffusers (`fixtures_schedule.py`).
    pub fn full(n: usize, tokens: usize) -> Result<Self> {
        if n < 2 {
            // One step stretches 0 / 0 (diffusers returns NaN).
            return Err(Error::Config(
                "the full model's shifted schedule needs at least 2 steps".into(),
            ));
        }
        Self::shifted(&linspace_sigmas(n), &FULL_SHIFT, tokens)
    }

    /// `FlowMatchEulerDiscreteScheduler.set_timesteps(sigmas=…, mu=…)` with
    /// a shifting config: the exponential time shift by `μ` for `tokens`,
    /// then the optional stretch to `shift_terminal`, in f32 as numpy does
    /// it; plus the terminal 0.
    pub fn shifted(sigmas: &[f32], cfg: &ShiftConfig, tokens: usize) -> Result<Self> {
        let mu = cfg.mu(tokens);
        // numpy: the Python float `exp(μ)` meets an f32 array, so f32 math.
        let e = mu.exp() as f32;
        let mut s: Vec<f32> = sigmas.iter().map(|&t| e / (e + (1.0 / t - 1.0))).collect();
        if let Some(term) = cfg.shift_terminal {
            let last = 1.0
                - *s.last()
                    .ok_or_else(|| Error::Config("empty sigma schedule".into()))?;
            let scale = last / (1.0 - term as f64) as f32;
            for v in &mut s {
                *v = 1.0 - (1.0 - *v) / scale;
            }
        }
        Self::from_sigmas(&s)
    }

    pub fn steps(&self) -> usize {
        self.sigmas.len() - 1
    }

    /// `(σ, σ')` of step `i`.
    pub fn step(&self, i: usize) -> (f32, f32) {
        (self.sigmas[i], self.sigmas[i + 1])
    }

    /// The DiT timestep of step `i` (`σ · 1000`).
    pub fn timestep(&self, i: usize) -> f32 {
        self.sigmas[i] * TIMESTEP_SCALE
    }
}

/// `np.linspace(1.0, 1 / n, n)` cast to f32: `i·step + 1` in f64 with the
/// last value exactly `1 / n`.
pub fn linspace_sigmas(n: usize) -> Vec<f32> {
    let (start, stop) = (1.0f64, 1.0 / n as f64);
    if n == 1 {
        return vec![start as f32];
    }
    let step = (stop - start) / (n - 1) as f64;
    (0..n)
        .map(|i| {
            if i == n - 1 {
                stop as f32
            } else {
                (i as f64 * step + start) as f32
            }
        })
        .collect()
}

/// A shifting scheduler config (the keys `set_timesteps` reads when
/// `use_dynamic_shifting` is on, `time_shift_type` exponential).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShiftConfig {
    pub base_seq_len: usize,
    pub max_seq_len: usize,
    pub base_shift: f64,
    pub max_shift: f64,
    pub shift_terminal: Option<f32>,
}

impl ShiftConfig {
    /// `calculate_shift(tokens, base_seq_len, max_seq_len, base_shift, max_shift)`.
    pub fn mu(&self, tokens: usize) -> f64 {
        calculate_shift(
            tokens,
            self.base_seq_len,
            self.max_seq_len,
            self.base_shift,
            self.max_shift,
        )
    }
}

/// The full transformer's scheduler: LTX-2.5's `scheduler/` config
/// (base 1024 → 0.95, max 4096 → 2.05, exponential) with the model card's
/// `use_dynamic_shifting=True, shift_terminal=0.1`.
pub const FULL_SHIFT: ShiftConfig = ShiftConfig {
    base_seq_len: 1024,
    max_seq_len: 4096,
    base_shift: 0.95,
    max_shift: 2.05,
    shift_terminal: Some(0.1),
};

/// The full transformer's default step count (`num_inference_steps`).
pub const FULL_STEPS: usize = 30;

/// `calculate_shift`: the dynamic-shift `mu` for an image sequence length
/// (unused by the distilled recipe; the full model's [`Schedule::full`]).
pub fn calculate_shift(
    seq_len: usize,
    base_seq_len: usize,
    max_seq_len: usize,
    base_shift: f64,
    max_shift: f64,
) -> f64 {
    let m = (max_shift - base_shift) / (max_seq_len as f64 - base_seq_len as f64);
    let b = base_shift - m * base_seq_len as f64;
    seq_len as f64 * m + b
}

/// The scheduler's exponential time shift: `e^μ / (e^μ + (1/σ − 1))`.
pub fn time_shift_exponential(mu: f64, sigma: f64) -> f64 {
    let e = mu.exp();
    e / (e + (1.0 / sigma - 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `scripts/reference/fixtures_schedule.py`: diffusers' `scheduler.sigmas`
    /// and `.timesteps` (f32 bits) for `(steps, tokens)`.
    #[rustfmt::skip]
    const REF: &[(usize, usize, &[u32], &[u32])] = &[
        (3, 12, &[0x3f800000, 0x3f20d486, 0x3dccccd0, 0x00000000], &[0x447a0000, 0x441d0f8b, 0x42c80003]),
        (30, 1024, &[0x3f800000, 0x3f7cb28e, 0x3f794114, 0x3f75a934, 0x3f71e85f, 0x3f6dfbca, 0x3f69e064, 0x3f6592d3, 0x3f610f6c, 0x3f5c5223, 0x3f57567f, 0x3f521793, 0x3f4c8fe8, 0x3f46b968, 0x3f408d50, 0x3f3a040c, 0x3f331520, 0x3f2bb6fc, 0x3f23ded6, 0x3f1b8075, 0x3f128dea, 0x3f08f748, 0x3efd548c, 0x3ee72396, 0x3ecf2aa8, 0x3eb53096, 0x3e98f238, 0x3e744034, 0x3e30b748, 0x3dccccd8, 0x00000000], &[0x447a0000, 0x4476c65f, 0x4473698e, 0x446fe73d, 0x446c3ced, 0x446867e3, 0x44646522, 0x44603162, 0x445bc90f, 0x44572836, 0x44524a78, 0x444d2b06, 0x4447c489, 0x44421110, 0x443c0a00, 0x4435a7f4, 0x442ee2a1, 0x4427b0b2, 0x4420079d, 0x4417db72, 0x440f1e97, 0x4405c17c, 0x43f76491, 0x43e1b8c0, 0x43ca4fa8, 0x43b0f172, 0x43955c8b, 0x436e86b3, 0x432c92fc, 0x42c8000b]),
        (30, 4096, &[0x3f800000, 0x3f7eb580, 0x3f7d56a0, 0x3f7be16c, 0x3f7a53b1, 0x3f78aaee, 0x3f76e44f, 0x3f74fc86, 0x3f72efd5, 0x3f70b9e3, 0x3f6e559d, 0x3f6bbd13, 0x3f68e94c, 0x3f65d1fa, 0x3f626d34, 0x3f5eaf03, 0x3f5a88da, 0x3f55e8d7, 0x3f50b8b8, 0x3f4adc7c, 0x3f44305a, 0x3f3c85e4, 0x3f339fbe, 0x3f292b10, 0x3f1cb540, 0x3f0d9b19, 0x3ef5d806, 0x3ec66bc0, 0x3e8840f0, 0x3dccccd0, 0x00000000], &[0x447a0000, 0x4478bd3f, 0x44776698, 0x4475fa23, 0x447475bb, 0x4472d6ec, 0x44711af5, 0x446f3e9b, 0x446d3e36, 0x446b1588, 0x4468bf9b, 0x446636a5, 0x446373d4, 0x44606f0e, 0x445d1ea5, 0x445976e9, 0x445569a5, 0x4450e562, 0x444bd464, 0x44461b51, 0x443f9738, 0x44381ac1, 0x442f6a00, 0x4425340e, 0x44190900, 0x440a4976, 0x43f014f6, 0x43c1c53a, 0x43850f6a, 0x42c80003]),
        (30, 6240, &[0x3f800000, 0x3f7f40c0, 0x3f7e74b6, 0x3f7d9a8e, 0x3f7cb0c3, 0x3f7bb597, 0x3f7aa708, 0x3f7982c0, 0x3f784604, 0x3f76ed9e, 0x3f7575c7, 0x3f73d9fd, 0x3f7214d2, 0x3f701fb7, 0x3f6df2a4, 0x3f6b83aa, 0x3f68c65e, 0x3f65aaf5, 0x3f621d28, 0x3f5e0260, 0x3f593713, 0x3f538ab5, 0x3f4cb920, 0x3f445f8a, 0x3f39e939, 0x3f2c6b46, 0x3f1a5bb6, 0x3f00ef5a, 0x3eb4fd44, 0x3dccccd0, 0x00000000], &[0x447a0000, 0x4479453c, 0x44787dfa, 0x4477a8ef, 0x4476c49e, 0x4475cf55, 0x4474c71e, 0x4473a9b0, 0x44727460, 0x4471240c, 0x446fb504, 0x446e22e1, 0x446c6855, 0x446a7ef9, 0x44685ef4, 0x4465fe94, 0x446351b8, 0x446048f3, 0x445cd079, 0x4458ce52, 0x44541fc9, 0x444e9575, 0x4447ecc9, 0x443fc54d, 0x44358dc2, 0x442860c2, 0x4416bd90, 0x43fbd37c, 0x43b0bf54, 0x42c80003]),
        (30, 8160, &[0x3f800000, 0x3f7f7cea, 0x3f7ef0be, 0x3f7e5a8d, 0x3f7db932, 0x3f7d0b64, 0x3f7c4fa8, 0x3f7b8439, 0x3f7aa70d, 0x3f79b5b5, 0x3f78ad4a, 0x3f778a56, 0x3f7648a7, 0x3f74e315, 0x3f735344, 0x3f719142, 0x3f6f92f4, 0x3f6d4b61, 0x3f6aa98a, 0x3f6796b8, 0x3f63f3ea, 0x3f5f95a0, 0x3f5a3cd7, 0x3f538acf, 0x3f4aea0c, 0x3f3f603a, 0x3f2f27e4, 0x3f16adf2, 0x3edafb40, 0x3dccccc8, 0x00000000], &[0x447a0000, 0x44797ffd, 0x4478f71a, 0x4478646e, 0x4477c6db, 0x44771d20, 0x447665ca, 0x44759f20, 0x4474c723, 0x4473db73, 0x4472d93a, 0x4471bd18, 0x447082f3, 0x446f25c3, 0x446d9f50, 0x446be7da, 0x4469f582, 0x4467bb9d, 0x44652991, 0x44622930, 0x445e9c33, 0x445a581e, 0x44551f6a, 0x444e958e, 0x44462890, 0x443ae3f9, 0x442b0cf5, 0x441325de, 0x43d5d95c, 0x42c7fffb]),
        (40, 20000, &[0x3f800000, 0x3f7fd89f, 0x3f7faeeb, 0x3f7f834e, 0x3f7f5528, 0x3f7f2476, 0x3f7ef098, 0x3f7eb9c3, 0x3f7e7f8b, 0x3f7e41ba, 0x3f7dff77, 0x3f7db88b, 0x3f7d6d2d, 0x3f7d1bab, 0x3f7cc3d0, 0x3f7c6564, 0x3f7bfeed, 0x3f7b8fc8, 0x3f7b1643, 0x3f7a911a, 0x3f79fed0, 0x3f795d12, 0x3f78a955, 0x3f77e06d, 0x3f76fe89, 0x3f75fe96, 0x3f74da39, 0x3f7388c4, 0x3f71ff34, 0x3f702de1, 0x3f6e0040, 0x3f6b56c5, 0x3f680315, 0x3f63bc92, 0x3f5e0a59, 0x3f561336, 0x3f4a2486, 0x3f364d4e, 0x3f0eca44, 0x3dccccd0, 0x00000000], &[0x447a0000, 0x4479d98b, 0x4479b0d1, 0x4479863a, 0x44795929, 0x4479299b, 0x4478f6f4, 0x4478c168, 0x4478888e, 0x44784c30, 0x44780b7a, 0x4477c638, 0x44777c9e, 0x44772d05, 0x4476d739, 0x44767b04, 0x447616f3, 0x4475aa69, 0x447533bd, 0x4474b1b3, 0x447422d7, 0x447384e4, 0x4472d55d, 0x4472112a, 0x44713492, 0x44703a9e, 0x446f1d1c, 0x446dd38f, 0x446c5339, 0x446a8cce, 0x44686c3e, 0x4465d2bc, 0x44629303, 0x445e6627, 0x4458d61b, 0x44510ec3, 0x444567ab, 0x4432077e, 0x440b7186, 0x42c80003]),
        (8, 6240, &[0x3f800000, 0x3f796355, 0x3f70be80, 0x3f64f637, 0x3f53f3d8, 0x3f393f25, 0x3f093f36, 0x3dccccd8, 0x00000000], &[0x447a0000, 0x44738b01, 0x446b1a09, 0x445f9872, 0x444efc21, 0x4434e7aa, 0x440607bb, 0x42c8000b]),
        (2, 500, &[0x3f800000, 0x3dccccd0, 0x00000000], &[0x447a0000, 0x42c80003]),
    ];

    #[test]
    fn ots_subsamples_use_the_distilled_endpoints() {
        let indices: &[&[usize]] = &[
            &[0],
            &[0, 7],
            &[0, 4, 7],
            &[0, 2, 5, 7],
            &[0, 2, 4, 5, 7],
            &[0, 1, 3, 4, 6, 7],
            &[0, 1, 2, 4, 5, 6, 7],
            &[0, 1, 2, 3, 4, 5, 6, 7],
        ];
        for ids in indices {
            let expected: Vec<_> = ids.iter().map(|&i| DISTILLED[i]).collect();
            let ladder = Schedule::distilled_steps(ids.len()).unwrap();
            assert_eq!(ladder, Schedule::from_sigmas(&expected).unwrap());
        }
        assert!(Schedule::distilled_steps(0).is_err());
        assert!(Schedule::distilled_steps(9).is_err());
    }

    #[test]
    fn distilled_ladder_ends_at_zero_and_scales_timesteps() {
        let s = Schedule::distilled();
        assert_eq!(s.steps(), 8);
        assert_eq!(s.step(7), (0.421875, 0.0));
        assert_eq!(s.timestep(0), 1000.0);
        assert_eq!(s.timestep(5), 909.375);
        // The two-stage and temporal tails are suffixes of the distilled ladder.
        assert!(DISTILLED.ends_with(&STAGE_2));
        assert_eq!(&DISTILLED[4..], &TEMPORAL_ROUND);
    }

    #[test]
    fn linear_matches_numpy_linspace() {
        // np.linspace(1.0, 1/4, 4) = [1.0, 0.75, 0.5, 0.25]
        assert_eq!(
            Schedule::linear(4).unwrap().sigmas,
            vec![1.0, 0.75, 0.5, 0.25, 0.0]
        );
        assert_eq!(Schedule::linear(1).unwrap().sigmas, vec![1.0, 0.0]);
    }

    #[test]
    fn rejects_non_decreasing_or_out_of_range() {
        assert!(Schedule::from_sigmas(&[1.0, 1.0]).is_err());
        assert!(Schedule::from_sigmas(&[1.5, 0.5]).is_err());
        assert!(Schedule::from_sigmas(&[]).is_err());
    }

    #[test]
    fn full_schedule_matches_diffusers() {
        for &(n, tokens, sig, ts) in REF {
            let s = Schedule::full(n, tokens).unwrap();
            let got: Vec<u32> = s.sigmas.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got, sig, "sigmas n={n} tokens={tokens}: {:?}", s.sigmas);
            let t: Vec<u32> = (0..s.steps()).map(|i| s.timestep(i).to_bits()).collect();
            assert_eq!(t, ts, "timesteps n={n} tokens={tokens}");
        }
        assert!(Schedule::full(1, 100).is_err());
    }

    #[test]
    fn linspace_matches_numpy() {
        // np.linspace(1.0, 1/7, 7).astype(np.float32) and 1/30.
        let s = linspace_sigmas(7);
        assert_eq!(s.len(), 7);
        assert_eq!(s[6], (1.0f64 / 7.0) as f32);
        assert_eq!(s[0], 1.0);
        for &(n, _, sig, _) in REF {
            // The unshifted ladder is the shift's input; its first value
            // stays exactly 1 through the shift and stretch.
            assert_eq!(linspace_sigmas(n)[0].to_bits(), sig[0]);
        }
    }

    #[test]
    fn shift_matches_the_scheduler_config() {
        // LTX-2.5 scheduler config: base 1024 → 0.95, max 4096 → 2.05.
        assert!((calculate_shift(1024, 1024, 4096, 0.95, 2.05) - 0.95).abs() < 1e-12);
        assert!((calculate_shift(4096, 1024, 4096, 0.95, 2.05) - 2.05).abs() < 1e-12);
        assert!((time_shift_exponential(0.0, 0.5) - 0.5).abs() < 1e-12);
    }
}
