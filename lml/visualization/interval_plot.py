"""Graf predikčních intervalů bez předpokladu tvaru rozdělení chyb."""
from lml.network.calibration import intervals


def draw_intervals(ax, calibration, output, prediction):
    rows = intervals(calibration, output, prediction)
    ax.clear()
    colors = ('#166534', '#268456', '#78a58a')
    for i, ((level, low, high, _), color) in enumerate(zip(rows, colors)):
        if low is None:
            continue
        ax.plot([low, high], [i, i], color=color, linewidth=8, solid_capstyle='round')
        ax.plot(prediction, i, marker='o', color='#17334c', markersize=5)
    ax.axvline(prediction, color='#17334c', linestyle='--', linewidth=1,
               label='Bodová predikce')
    ax.set_yticks(range(len(rows)), [f'{level} %' if low is not None
                                    else f'{level} % – nedostupný'
                                    for level, low, _, _ in rows])
    ax.set_ylim(-.6, len(rows) - .4)
    if all(low is None or high == low for _, low, high, _ in rows):
        margin = max(abs(prediction) * .05, .01)
        ax.set_xlim(prediction - margin, prediction + margin)
    ax.set_xlabel('Hodnota výstupu')
    ax.set_title(f'Predikční intervaly | odhad: {prediction:.6g}', fontsize=11)
    ax.grid(axis='x', alpha=.2)
    return rows
