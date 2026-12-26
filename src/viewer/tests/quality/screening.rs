use super::*;

#[gpui::test]
fn only_likely_pa_can_reach_confirmation(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    window.simulate_keystrokes("m");
    let file = flat_png();
    for (verdict, expected) in [
        (Decision::Ap, "Likely AP"),
        (Decision::Lateral, "Likely lateral"),
        (Decision::Other, "Unlikely chest X-ray"),
        (Decision::Uncertain, "Image or view uncertain"),
    ] {
        drop_files(&mut window, vec![file.path().into()]);
        viewer.update(cx, |v, _| {
            assert_eq!(ready(v).quality, State::Unscreened);
            v.analysis.start();
        });
        window.simulate_keystrokes("q");
        viewer.update(cx, |v, cx| {
            let source = ready(v).frame.source.clone();
            assert_eq!(ready(v).quality, State::Pending(Stage::View));
            v.finish_analysis(&source, State::Screened(Ok(verdict)), cx);
            for cmd in [
                Action::Retry(Stage::View),
                Action::Confirm,
                Action::Retry(Stage::Quality),
            ] {
                act(v, cmd, cx);
            }
            assert_eq!(ready(v).quality, State::Screened(Ok(verdict)));
            assert!(!v.analysis.busy());
        });
        window.simulate_keystrokes("i q q");
        let status = tree(&mut window);
        assert!(status.contains(expected) && status.contains("Checks unavailable"));
        assert!(!status.contains(CONFIRM));
        assert!(!status.contains("Below cutoff") && !status.contains("Flagged"));
        window.simulate_keystrokes("escape");
    }
}

#[gpui::test]
fn a_failed_screen_can_only_retry_view_and_never_confirms(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = flat_png();
    drop_files(&mut window, vec![file.path().into()]);
    viewer.update(cx, |v, _| {
        v.analysis.start();
    });
    window.simulate_keystrokes("m q");
    assert!(tree(&mut window).contains("Identifying view locally"));
    for (error, expected) in [
        (Error::Missing, "View model unavailable"),
        (Error::Incompatible, "View model rejected"),
        (Error::Failed, "View check failed"),
        (Error::Cancelled, "Check cancelled"),
    ] {
        viewer.update(cx, |v, cx| {
            let source = ready(v).frame.source.clone();
            assert_eq!(ready(v).quality, State::Pending(Stage::View));
            if error == Error::Cancelled {
                act(v, Action::Cancel(Stage::View), cx);
                v.finish_analysis(&source, State::Screened(Ok(Decision::Pa)), cx);
            } else {
                v.finish_analysis(&source, State::Screened(Err(error)), cx);
            }
            act(v, Action::Confirm, cx);
            act(v, Action::Retry(Stage::Quality), cx);
            assert_eq!(ready(v).quality, State::Screened(Err(error)));
            assert!(!v.analysis.busy());
        });
        let status = tree(&mut window);
        assert!(status.contains(expected) && status.contains("Retry view"));
        assert!(!status.contains("Below cutoff") && !status.contains("Flagged"));
        if error == Error::Missing {
            assert!(status.contains("view-v1.onnx") && !status.contains("quality-v1.onnx"));
        }
        viewer.update(cx, |v, cx| {
            v.analysis.start();
            act(v, Action::Retry(Stage::View), cx);
        });
    }
    viewer.update(cx, |v, cx| {
        let source = ready(v).frame.source.clone();
        v.finish_analysis(&source, State::Screened(Ok(Decision::Pa)), cx);
        assert!(!v.analysis.busy());
    });
    assert!(tree(&mut window).contains(CONFIRM));
}

#[gpui::test]
fn a_late_pa_screen_cannot_unlock_a_replacement(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = flat_png();
    drop_files(&mut window, vec![file.path().into()]);
    let (source, token) = viewer.update(cx, |v, _| {
        (ready(v).frame.source.clone(), v.analysis.start())
    });
    window.simulate_keystrokes("m q escape");
    assert!(token.load(Ordering::Relaxed));
    drop_files(&mut window, vec![file.path().into()]);
    window.simulate_keystrokes("q");
    viewer.update(cx, |v, cx| {
        v.finish_analysis(&source, State::Screened(Ok(Decision::Pa)), cx);
        assert_eq!(ready(v).quality, State::Pending(Stage::View));
        assert!(v.analysis.busy());
    });
    let status = tree(&mut window);
    assert!(status.contains("Low contrast") && !status.contains("Likely PA"));
    assert!(!status.contains(CONFIRM));
}

#[gpui::test]
fn display_edits_preserve_the_active_confirmation(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = flat_png();
    drop_files(&mut window, vec![file.path().into()]);
    screen_as_pa(&mut window, &viewer, cx, "m q");
    let confirm = viewer.read_with(cx, |v, _| {
        Command::Analysis(v.analysis_revision, Action::Confirm)
    });
    window.simulate_keystrokes("i p");
    assert!(viewer.read_with(cx, |v, _| ready(v).frame.display.inverted));
    window.dispatch_action(confirm);
    window.run_until_parked();
    viewer.read_with(cx, |v, _| {
        assert_eq!(ready(v).quality, State::Finished(Err(Error::LowContrast)));
    });
}

#[gpui::test]
fn a_delayed_confirmation_cannot_authorize_another_pa(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = flat_png();
    drop_files(&mut window, vec![file.path().into()]);
    screen_as_pa(&mut window, &viewer, cx, "m q");
    let stale = viewer.read_with(cx, |v, _| {
        Command::Analysis(v.analysis_revision, Action::Confirm)
    });

    // Reopening even the same file requires its own confirmation.
    drop_files(&mut window, vec![file.path().into()]);
    screen_as_pa(&mut window, &viewer, cx, "q");
    window.dispatch_action(stale);
    window.run_until_parked();
    viewer.read_with(cx, |v, _| {
        assert_eq!(ready(v).quality, State::Screened(Ok(Decision::Pa)));
        assert!(!v.analysis.busy());
    });
}

#[gpui::test]
fn reopening_a_panel_cannot_reactivate_a_dismissed_confirmation(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = flat_png();
    drop_files(&mut window, vec![file.path().into()]);
    screen_as_pa(&mut window, &viewer, cx, "m q");
    let stale = viewer.read_with(cx, |v, _| {
        Command::Analysis(v.analysis_revision, Action::Confirm)
    });
    window.simulate_keystrokes("escape q");
    window.dispatch_action(stale);
    window.run_until_parked();
    viewer.read_with(cx, |v, _| {
        assert!(ready(v).quality_panel.is_some());
        assert_eq!(ready(v).quality, State::Screened(Ok(Decision::Pa)));
        assert!(!v.analysis.busy());
    });
}

#[gpui::test]
fn cancellation_expires_before_a_retry_of_the_same_stage(cx: &mut TestAppContext) {
    let (mut window, viewer) = launch(cx);
    let file = flat_png();
    drop_files(&mut window, vec![file.path().into()]);
    viewer.update(cx, |v, _| {
        v.analysis.start();
    });
    window.simulate_keystrokes("m q");
    viewer.update(cx, |v, cx| {
        let first = v.analysis_revision;
        let source = ready(v).frame.source.clone();
        v.finish_analysis(&source, State::Screened(Err(Error::Missing)), cx);
        let retry = v.analysis.start();
        act(v, Action::Retry(Stage::View), cx);
        v.quality_action(first, Action::Cancel(Stage::View), cx);
        assert_eq!(ready(v).quality, State::Pending(Stage::View));
        assert!(!retry.load(Ordering::Relaxed));
        act(v, Action::Cancel(Stage::View), cx);
        assert!(retry.load(Ordering::Relaxed));
        v.finish_analysis(&source, State::Screened(Ok(Decision::Pa)), cx);
        assert_eq!(ready(v).quality, State::Screened(Err(Error::Cancelled)));
        assert!(!v.analysis.busy());
    });
}
