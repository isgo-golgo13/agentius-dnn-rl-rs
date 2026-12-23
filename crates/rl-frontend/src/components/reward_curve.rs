//! The reward curve, drawn as inline SVG.

use leptos::prelude::*;

const WIDTH: f32 = 640.0;
const HEIGHT: f32 = 240.0;
const LEFT: f32 = 56.0;
const RIGHT: f32 = 624.0;
const TOP: f32 = 20.0;
const BOTTOM: f32 = 204.0;

/// The mean of each value and the `window - 1` values before it.
fn moving_average(values: &[f32], window: usize) -> Vec<f32> {
    let window = window.max(1);
    values
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let start = (index + 1).saturating_sub(window);
            let slice = values.get(start..=index).unwrap_or(&[]);
            slice.iter().sum::<f32>() / slice.len().max(1) as f32
        })
        .collect()
}

/// SVG polyline points for `values` scaled into the plot area.
fn points(values: &[f32], low: f32, high: f32) -> String {
    let span = (high - low).max(f32::EPSILON);
    let last = values.len().saturating_sub(1).max(1) as f32;
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let x = LEFT + (RIGHT - LEFT) * (index as f32 / last);
            let y = BOTTOM - (BOTTOM - TOP) * ((value - low) / span);
            format!("{x:.1},{y:.1}")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Per-episode return (thin, dim) with its ten-episode moving average
/// (gold) on top. The vertical axis runs from the lowest to the highest
/// return in the run.
#[component]
pub fn RewardCurve(
    /// The return of every episode, in order.
    returns: Vec<f32>,
) -> impl IntoView {
    let low = returns.iter().copied().fold(f32::INFINITY, f32::min);
    let high = returns.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (low, high) = if returns.is_empty() {
        (0.0, 1.0)
    } else if (high - low).abs() < f32::EPSILON {
        (low - 0.5, high + 0.5)
    } else {
        (low, high)
    };

    let raw = points(&returns, low, high);
    let smooth = points(&moving_average(&returns, 10), low, high);
    let view_box = format!("0 0 {WIDTH} {HEIGHT}");
    let episodes = format!("{} EPISODES", returns.len());

    view! {
        <svg class="curve" viewBox=view_box role="img" aria-label="Return per episode">
            <line x1=LEFT y1=TOP x2=LEFT y2=BOTTOM stroke="#262626" stroke-width="1" />
            <line x1=LEFT y1=BOTTOM x2=RIGHT y2=BOTTOM stroke="#262626" stroke-width="1" />
            <text x={LEFT - 8.0} y={TOP + 5.0} text-anchor="end">{format!("{high:.2}")}</text>
            <text x={LEFT - 8.0} y=BOTTOM text-anchor="end">{format!("{low:.2}")}</text>
            <text x=RIGHT y={BOTTOM + 24.0} text-anchor="end">{episodes}</text>
            <polyline points=raw fill="none" stroke="#5a5a5a" stroke-width="1" />
            <polyline points=smooth fill="none" stroke="#ffd700" stroke-width="2" />
        </svg>
    }
}
