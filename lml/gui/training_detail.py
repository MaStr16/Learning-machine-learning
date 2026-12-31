import math
import tkinter as tk
from tkinter import ttk


DEFAULT_REGRESSION_LOWER_TOLERANCE = 0.1
DEFAULT_REGRESSION_TOLERANCE = 1.0


def regression_errors(actual, predicted):
    """Vrátí odchylky predikce − skutečnost a největší absolutní chybu."""
    errors = [float(p) - float(a) for a, p in zip(actual, predicted, strict=True)]
    return errors, max(abs(error) for error in errors)


def regression_tag(error, tolerance, lower_tolerance=0.0):
    """Hodnotí celý řádek podle nejhoršího z jeho výstupů."""
    if error <= lower_tolerance:
        return 'regression_exact'
    if error <= tolerance:
        return 'regression_acceptable'
    return 'regression_large'


def format_error(error):
    # U velmi malých nenulových chyb zachováme vědecký zápis.
    return '0' if error == 0 else f'{error:+.6g}'


class TrainingDetail:
    def __init__(self, root, epochs, project):
        self.window = tk.Toplevel(root)
        self.window.withdraw()  # Zobrazí se až na žádost uživatele.
        self.window.title('Detail trénování neuronové sítě')
        self.window.geometry('850x560')
        self.window.protocol('WM_DELETE_WINDOW', self.window.withdraw)
        self.epochs = epochs
        self.regression = project.task == 'regression'
        self.lower_tolerance = DEFAULT_REGRESSION_LOWER_TOLERANCE
        self.tolerance = DEFAULT_REGRESSION_TOLERANCE
        self.regression_row_errors = {}
        self.previous_loss = None
        frame = ttk.Frame(self.window, padding=12)
        frame.pack(fill='both', expand=True)
        self.status = ttk.Label(frame, text='Trénování probíhá…')
        self.status.pack(anchor='w', pady=8)
        self.summary = ttk.Label(frame, text='Training loss: — | Test loss: — | Accuracy: —')
        self.summary.pack(anchor='w', pady=8)
        tabs = ttk.Notebook(frame)
        tabs.pack(fill='both', expand=True)
        self.loss_table = self.table(tabs, 'Průběh trénování', ('Epocha', 'Loss', 'Změna loss'))
        columns = (
            ['#']
            + ['X: ' + c for c in project.inputs]
            + ['Skutečnost: ' + c for c in project.outputs]
            + ['Predikce: ' + c for c in project.outputs]
        )
        if self.regression:
            columns += ['Odchylka: ' + c for c in project.outputs] + ['Max. abs. chyba']
        else:
            columns += ['Výsledek']
        self.test_table = self.table(tabs, 'Testovací data', columns,
                                     regression=self.regression)
        self.test_table.tag_configure('correct', foreground='#16743b')
        self.test_table.tag_configure('wrong', foreground='#b42318')
        if self.regression:
            # Světlé pozadí s tmavým písmem je čitelné i u žlutého hodnocení.
            self.test_table.tag_configure('regression_exact',
                                          background='#dcfce7', foreground='#166534')
            self.test_table.tag_configure('regression_acceptable',
                                          background='#fef3c7', foreground='#854d0e')
            self.test_table.tag_configure('regression_large',
                                          background='#fee2e2', foreground='#991b1b')

    def table(self, tabs, title, columns, regression=False):
        frame = ttk.Frame(tabs)
        tabs.add(frame, text=title)
        if regression:
            self.tolerance_controls(frame)
        tree = ttk.Treeview(frame, columns=columns, show='headings')
        scroll = ttk.Scrollbar(frame, orient='vertical', command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        horizontal = ttk.Scrollbar(frame, orient='horizontal', command=tree.xview)
        horizontal.pack(side='bottom', fill='x')
        tree.configure(xscrollcommand=horizontal.set)
        tree.pack(fill='both', expand=True)
        for column in columns:
            tree.heading(column, text=column)
            width = 145 if regression and column.startswith(('Odchylka:', 'Skutečnost:', 'Predikce:')) else 100
            tree.column(column, width=width, minwidth=45, anchor='center')
        return tree

    def tolerance_controls(self, frame):
        controls = ttk.Frame(frame, padding=(4, 4))
        controls.pack(side='top', fill='x')
        ttk.Label(controls, text='Spodní hranice chyby:').pack(side='left')
        self.lower_tolerance_value = tk.StringVar(master=self.window, value=f'{self.lower_tolerance:g}')
        lower_entry = ttk.Entry(controls, textvariable=self.lower_tolerance_value, width=8)
        lower_entry.pack(side='left', padx=6)
        lower_entry.bind('<Return>', self.apply_tolerance)

        ttk.Label(controls, text='Horní hranice chyby:').pack(side='left')
        self.tolerance_value = tk.StringVar(master=self.window, value=f'{self.tolerance:g}')
        entry = ttk.Entry(controls, textvariable=self.tolerance_value, width=8)
        entry.pack(side='left', padx=6)
        entry.bind('<Return>', self.apply_tolerance)
        ttk.Button(controls, text='Použít', command=self.apply_tolerance).pack(side='left')
        ttk.Label(controls, text='(v jednotkách výstupů)').pack(side='left', padx=8)

        self.tolerance_message = ttk.Label(frame, padding=(4, 0, 4, 4))
        self.tolerance_message.pack(side='top', anchor='w')
        self.show_tolerance_legend()

    def show_tolerance_legend(self):
        self.tolerance_message.config(
            text=f'Zelená: do {self.lower_tolerance:g} včetně  |  '
                 f'Žlutá: nad {self.lower_tolerance:g} až do {self.tolerance:g} včetně  |  '
                 f'Červená: nad {self.tolerance:g} (max. abs. chyba)',
            foreground=''
        )

    def apply_tolerance(self, event=None):
        try:
            lower = float(self.lower_tolerance_value.get().strip().replace(',', '.'))
            tolerance = float(self.tolerance_value.get().strip().replace(',', '.'))
            if not all(math.isfinite(value) and value >= 0 for value in (lower, tolerance)):
                raise ValueError
        except ValueError:
            self.tolerance_message.config(
                text='Zadej dvě nezáporné konečné hodnoty tolerance.',
                foreground='#b42318'
            )
            return

        if lower > tolerance:
            self.tolerance_message.config(
                text='Spodní hranice nesmí být vyšší než horní hranice.',
                foreground='#b42318'
            )
            return

        self.lower_tolerance = lower
        self.tolerance = tolerance
        # Přepočítáme pouze barvy; model ani predikce se nijak nemění.
        for item, error in self.regression_row_errors.items():
            self.test_table.item(item, tags=(regression_tag(error, tolerance, lower),))
        self.show_tolerance_legend()

    def add_epoch(self, epoch, loss):
        change = '—' if self.previous_loss is None else f'{loss - self.previous_loss:+.6f}'
        item = self.loss_table.insert('', 'end', values=(epoch, f'{loss:.6f}', change))
        self.loss_table.see(item)
        self.previous_loss = loss
        self.status.config(text=f'Epocha {epoch}/{self.epochs}')

    def finish(self, result):
        self.status.config(text='Trénování dokončeno')
        self.summary.config(text=f"Poslední training loss: {result['losses'][-1]:.6f} | Test loss: {result['test_loss']:.6f} | {result['metric']}")
        for i, row in enumerate(result['test_predictions'], 1):
            if self.regression:
                errors, max_error = regression_errors(row['actual'], row['predicted'])
                # Výpočty využívají původní hodnoty, zaokrouhlujeme jen zobrazení.
                values = (
                    [i] + row['inputs']
                    + [f'{v:.6g}' for v in row['actual']]
                    + [f'{v:.6g}' for v in row['predicted']]
                    + [format_error(error) for error in errors]
                    + [f'{max_error:.6g}']
                )
                item = self.test_table.insert(
                    '', 'end', values=values,
                    tags=(regression_tag(max_error, self.tolerance, self.lower_tolerance),)
                )
                self.regression_row_errors[item] = max_error
            else:
                correct = row['correct']
                values = (
                    [i] + row['inputs'] + row['actual'] + row['predicted']
                    + ['—' if correct is None else ('Správně' if correct else 'Chybně')]
                )
                self.test_table.insert(
                    '', 'end', values=values,
                    tags=() if correct is None else ('correct' if correct else 'wrong',)
                )
        # Dokončení trénování nemění viditelnost okna.
