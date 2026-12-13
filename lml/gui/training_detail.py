import tkinter as tk
from tkinter import ttk


class TrainingDetail:
    def __init__(self, root, epochs, project):
        self.window = tk.Toplevel(root)
        self.window.withdraw()  # Zobrazí se až na žádost uživatele.
        self.window.title('Detail trénování neuronové sítě')
        self.window.geometry('850x560')
        self.window.protocol('WM_DELETE_WINDOW', self.window.withdraw)
        self.epochs = epochs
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
        self.test_table = self.table(tabs, 'Testovací data', ['#'] + ['X: '+c for c in project.inputs] + ['Skutečnost: '+c for c in project.outputs] + ['Predikce: '+c for c in project.outputs] + ['Výsledek'])
        self.test_table.tag_configure('correct', foreground='#16743b')
        self.test_table.tag_configure('wrong', foreground='#b42318')

    def table(self, tabs, title, columns):
        frame = ttk.Frame(tabs)
        tabs.add(frame, text=title)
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
            tree.column(column, width=100, minwidth=45, anchor='center')
        return tree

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
            correct = row['correct']
            self.test_table.insert('', 'end', values=[i]+row['inputs']+row['actual']+row['predicted']+['—' if correct is None else ('Správně' if correct else 'Chybně')], tags=() if correct is None else ('correct' if correct else 'wrong',))
        # Dokončení trénování nemění viditelnost okna.
