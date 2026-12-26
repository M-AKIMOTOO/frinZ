use super::*;

fn truth() -> [Station; 4] {
    [
        Station::default(),
        Station {
            phase_rad: -2.91,
            rate_hz: 0.116,
            tau_s: -41.3e-9,
        },
        Station {
            phase_rad: 2.83,
            rate_hz: -0.074,
            tau_s: 68.1e-9,
        },
        Station {
            phase_rad: -1.51,
            rate_hz: -0.142,
            tau_s: -15.7e-9,
        },
    ]
}

fn options(times: &[f64], antennas: usize, reference: usize) -> Options<'_> {
    Options {
        antennas,
        reference,
        times,
        interval: 1.0,
        padding: 4,
        search: true,
        delay_window: &[],
        rate_window: &[],
        max_iter: 30,
    }
}

fn baseline(a: usize, b: usize, channels: usize, times: &[f64]) -> Baseline {
    let df = 32e6 / channels as f64;
    let mut vis = Vec::new();
    for &t in times {
        for k in 0..channels {
            let f = k as f64 * df;
            let arg = |s: Station| s.phase_rad + TAU * (t * s.rate_hz + f * s.tau_s);
            let angle = arg(truth()[a]) - arg(truth()[b]);
            vis.push(Complex32::from_polar(0.3 + k as f32, angle as f32));
        }
    }
    Baseline::new(a, b, channels, df, &vis, None, 1.0)
}

fn check_station(s: Station, expected: Station) {
    let d = s.difference(expected);
    assert!(
        d.phase_rad.abs() < 2e-6 && d.rate_hz.abs() < 1e-7 && d.tau_s.abs() < 1e-14,
        "{s:?} vs {expected:?}"
    );
}

#[test]
fn recovers_sub_bin_slopes_and_wrapped_phases_for_every_reference() {
    let times = [0., 1., 2., 3., 5., 6., 7., 8., 9., 10.];
    let data = [
        baseline(1, 0, 32, &times),
        baseline(0, 2, 64, &times),
        baseline(2, 1, 64, &times),
        baseline(3, 0, 64, &times),
        baseline(1, 3, 64, &times),
        baseline(2, 3, 64, &times),
    ];
    for reference in 0..4 {
        let out = fit(&data, &options(&times, 4, reference)).unwrap();
        assert!(out.converged && out.loss < out.initial_loss && out.loss < 1e-12);
        assert_eq!(out.samples, (31 + 5 * 63) * times.len());
        for (a, &s) in out.stations.iter().enumerate() {
            assert_eq!(out.paths[a], if a == reference { 0 } else { 4 });
            check_station(s, truth()[a].difference(truth()[reference]));
        }
    }
}

#[test]
fn missing_direct_fringe_uses_closure_paths() {
    let times: Vec<_> = (0..12).map(f64::from).collect();
    let mut data = [
        baseline(1, 0, 32, &times),
        baseline(1, 2, 32, &times),
        baseline(3, 2, 32, &times),
        baseline(0, 3, 32, &times),
    ];
    // The fourth baseline is entirely flagged. Station 3 can only be
    // reached through the three-baseline path 3->2->1->0.
    data[3].samples.fill(Sample::default());
    let out = fit(&data, &options(&times, 4, 0)).unwrap();
    assert_eq!(out.paths, vec![0, 1, 1, 1]);
    assert!(out.converged);
    for (s, t) in out.stations.into_iter().zip(truth()) {
        check_station(s, t);
    }
}

#[test]
fn direct_and_indirect_paths_combine_with_eq16_weights_and_conjugation() {
    let vis = [Complex32::default(), Complex32::new(0., 1.)];
    let first = Baseline::new(0, 1, 2, 1., &vis, None, 2.);
    let second = Baseline::new(2, 1, 2, 1., &vis, None, 3.);
    let mut grid = [Complex32::default(); 2];
    let x = Edge {
        bl: &first,
        stride: 1,
        reverse: false,
    };
    let y = Edge {
        bl: &second,
        stride: 1,
        reverse: true,
    };
    add_path(&mut grid, 2, &[0], &[x]);
    add_path(&mut grid, 2, &[0], &[x, y]);
    assert_eq!(grid[0], Complex32::default());
    assert!((grid[1] - Complex32::new(0.5 * 36.0 / 13.0, 2.0)).norm() < 1e-6);
}

#[test]
fn gradient_and_hessian_match_finite_differences() {
    let times = [0., 1., 2.3, 4.];
    let mut data = [
        baseline(0, 1, 8, &times),
        baseline(2, 1, 16, &times),
        baseline(0, 2, 8, &times),
    ];
    data[0].reweight(0.4);
    data[2].samples[5] = Sample::default();
    let problem = Problem {
        data: &data,
        times: &times,
        duration: 4.,
        bandwidth: 32e6,
        index: vec![Some(0), None, Some(3)],
    };
    let x = DVector::from_vec(vec![1.1, 2.2, -4.4, -0.3, 3.2, 1.1]);
    let evaluate = |x: &DVector<f64>| {
        let mut g = DVector::zeros(6);
        let mut h = DMatrix::zeros(6, 6);
        let cost = problem.evaluate(x, Some((&mut g, &mut h)));
        (cost, g, h)
    };
    let (_, g, h) = evaluate(&x);
    let eps = 1e-5;
    for i in 0..x.len() {
        let mut d = DVector::zeros(x.len());
        d[i] = eps;
        let (plus, gp, _) = evaluate(&(&x + &d));
        let (minus, gm, _) = evaluate(&(&x - &d));
        assert!(((plus - minus) / (2. * eps) - g[i]).abs() < 1e-7);
        assert!(((gp - gm) / (2. * eps) - h.column(i)).amax() < 1e-7);
    }
}

#[test]
fn greenstadt_step_is_a_descent_direction() {
    let h = DMatrix::from_row_slice(2, 2, &[1., 2., 2., 1.]);
    let g = DVector::from_vec(vec![1., -1.]);
    assert!(g.dot(&direction(h, &g).0) < 0.);
}

#[test]
fn disconnected_and_unobservable_arrays_fail() {
    let t = [0., 1., 2.];
    let opts = options(&t, 4, 0);
    let data = [baseline(0, 1, 16, &t), baseline(2, 3, 16, &t)];
    assert!(fit(&data, &opts).is_err());
    let mut bl = baseline(0, 1, 16, &t);
    bl.samples.fill(Sample::default());
    assert!(fit(&[bl], &opts).is_err());
    assert!(
        fit(&[baseline(0, 1, 2, &t)], &opts).is_err(),
        "one nonzero frequency cannot determine delay"
    );
}

#[test]
fn wrong_peak_on_weak_direct_baseline_is_overruled_by_other_paths() {
    let times: Vec<_> = (0..32).map(f64::from).collect();
    let mut weak = baseline(0, 2, 64, &times);
    let mut rng = 55_u32;
    for (i, sample) in weak.samples.iter_mut().enumerate() {
        if sample.weight == 0.0 {
            continue;
        }
        // Weak true fringe plus a stronger coherent interferer and noise.
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        let noise = Complex32::from_polar(1., (TAU * rng as f64 / u32::MAX as f64) as f32);
        let wrong = Complex32::from_polar(0.2, (TAU * (i % 64) as f64 / 8.) as f32);
        let z = noise + wrong + sample.unit * 0.02;
        sample.unit = z / z.norm();
    }
    let options = options(&times, 3, 0);
    let mut data = vec![weak];
    let direct = fit(&data, &options).unwrap();
    assert!((direct.stations[2].tau_s - truth()[2].tau_s).abs() > 100e-9);
    data.push(baseline(0, 1, 64, &times));
    data.push(baseline(1, 2, 64, &times));
    let joint = fit(&data, &options).unwrap();
    assert_eq!(joint.paths[2], 2);
    assert!(joint.converged && joint.loss < joint.initial_loss);
    let err = joint.stations[2].difference(truth()[2]);
    assert!(
        err.tau_s.abs() < 2e-9 && err.rate_hz.abs() < 0.002 && err.phase_rad.abs() < 0.2,
        "{err:?}"
    );
}

#[test]
fn s3_uses_model_power_and_antenna_weights_not_observed_power() {
    let times = [0., 1.];
    let vis = [
        Complex32::new(-1., 0.),
        Complex32::new(0., 0.5),
        Complex32::new(-100., 0.),
        Complex32::new(-1., 0.),
        Complex32::new(0., 0.),
        Complex32::new(-1., 0.),
    ];
    let mut model = [Complex32::new(1., 0.); 6];
    model[1] = Complex32::new(2., 0.);
    model[5] = Complex32::default();
    let data = [Baseline::new(0, 1, 3, 1e6, &vis, Some(&model), 3.)];
    let problem = Problem {
        data: &data,
        times: &times,
        duration: 1.,
        bandwidth: 3e6,
        index: vec![None, Some(0)],
    };
    // Only two samples count: phase π/2 at weight 12 and π at weight 3.
    let s3 = problem.evaluate(&DVector::zeros(3), None);
    assert!((s3 - (2. * 12. + 4. * 3.)).abs() < 1e-12);
}

#[test]
fn iteration_limit_reports_a_partial_solution() {
    let times = [0., 1., 2., 3., 4., 5.];
    let data = [baseline(0, 1, 32, &times)];
    let mut opts = options(&times, 2, 0);
    opts.max_iter = 1;
    let out = fit(&data, &opts).unwrap();
    assert_eq!(out.iterations, 1);
    assert!(!out.converged && out.loss < out.initial_loss);
}
