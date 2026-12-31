import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from lml.storage.model_io import export_model
from lml.gui.model_dialog import choose_model
from lml.network.predictor import Predictor
from lml.visualization.interval_plot import draw_intervals
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# GUI Predikční aplikace
class PredictionGUI:
    def __init__(self, root, bundle):
        self.frame_widgets = []
        self.root=root; self.predictor=Predictor(bundle)
        self.project=p=bundle['project']

        # Okno
        root.title(p.title)
        root.geometry('650x700')
        canvas=tk.Canvas(root)
        canvas.pack(side='left',fill='both',expand=True)

        # Scrollbar
        scroll=ttk.Scrollbar(root,command=canvas.yview)
        scroll.pack(side='right',fill='y')
        canvas.configure(yscrollcommand=scroll.set)
        f=ttk.Frame(canvas,padding=20)
        item=canvas.create_window((0,0),window=f,anchor='nw')
        f.bind('<Configure>',lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>',lambda e: canvas.itemconfigure(item,width=e.width))

        ttk.Label(f,text=p.heading,font=('Segoe UI',18,'bold'),wraplength=550).pack(anchor='w')

        # Načtení hodnot dle vstupních proměnných
        self.vars={}
        for c in p.inputs:
            ttk.Label(f,text=p.labels.get(c,c)).pack(anchor='w',pady=(8,0))
            v=tk.StringVar(); self.vars[c]=v

            if c in bundle['numeric']:
                ttk.Entry(f,textvariable=v).pack(fill='x')
            else:
                cats=bundle['prep'].named_transformers_['category'].named_steps['onehotencoder'].categories_
                columns=[x for x in p.inputs if x not in bundle['numeric']]
                choices = [''] + list(cats[columns.index(c)])

                ttk.Combobox(
                    f,
                    textvariable=v,
                    values=choices,
                    state='readonly'
                ).pack(fill='x')

                v.set('')

        ttk.Label(
            f,
            text='Nevyplněné vstupy budou automaticky doplněny mediánem tréninkových dat. '
                 'Predikce může být méně spolehlivá.',
            wraplength=550,
            foreground='gray'
        ).pack(anchor='w', pady=(10, 0))

        # Predikční tlačítko a výsledky
        ttk.Button(f,text=p.button,command=self.predict).pack(fill='x',pady=12)
        self.result=ttk.Label(f,text='—',wraplength=550,font=('Segoe UI',14,'bold'))
        self.result.pack(anchor='w')
        self.tree=ttk.Treeview(f,columns=('output','class','prob'),show='headings',height=10)
        for c,t in [('output','Výstup'),('class','Třída'),('prob','Softmax (%)')]:
            self.tree.heading(c,text=t)
            self.tree.column(c,width=150)

        # Zobrazení tabulky pravděpodobností jen když je spuštěna klasifikace
        if p.task=='classification':
            self.tree.pack(fill='x',pady=10)

        # Grafik intervalů patří pouze k regresi a ke kalibrovaným modelům.
        self.calibration = bundle.get('calibration') if p.task == 'regression' else None
        self.interval_results = None
        if p.task == 'regression':
            self.interval_frame = ttk.LabelFrame(f, text='Nejistota predikce', padding=8)
            self.interval_frame.pack(fill='x', pady=(10, 0))
            if self.calibration is None:
                ttk.Label(self.interval_frame, text='Model nemá kalibrační data.',
                          wraplength=500).pack(anchor='w')
            else:
                n = self.calibration['count']
                ttk.Label(self.interval_frame,
                          text=f'Kalibrační řádky: {n} | Testovací řádky: {self.calibration["test_count"]}',
                          wraplength=500).pack(anchor='w')
                ttk.Label(self.interval_frame, text='Intervaly pro jednotlivé výstupy; '
                          'nikoli jistota pro konkrétní vstup.', wraplength=500).pack(anchor='w')
                if n < 19:
                    ttk.Label(self.interval_frame, text='Málo kalibračních dat: některé hladiny '
                              'nelze vypočítat.', foreground='#9a6700', wraplength=500).pack(anchor='w')
                self.interval_output = ttk.Combobox(self.interval_frame, state='readonly',
                    values=[f'{i+1}. {p.labels.get(c,c)}' for i,c in enumerate(p.outputs)])
                self.interval_output.current(0)
                if len(p.outputs) > 1:
                    self.interval_output.pack(fill='x', pady=4)
                self.interval_output.bind('<<ComboboxSelected>>', self.show_intervals)
                self.interval_text = ttk.Label(self.interval_frame, text='Nejprve vypočítej predikci.',
                                               wraplength=500, justify='left')
                self.interval_text.pack(anchor='w', pady=4)
                self.interval_figure = Figure(figsize=(5.4, 2.6), dpi=100, layout='constrained')
                self.interval_ax = self.interval_figure.add_subplot(111)
                self.interval_canvas = FigureCanvasTkAgg(self.interval_figure, master=self.interval_frame)

        ttk.Button(f,text='Exportovat model',command=self.export).pack(fill='x',pady=(12,3))
        ttk.Button(f,text='Importovat model',command=lambda: choose_model(root,self.replace_model)).pack(fill='x')
        self.frame_widgets = [canvas, scroll]
        root.bind('<Return>',lambda e:self.predict())

    # Export vytvořeného modelu ve formátu .lml
    def export(self):
        path=filedialog.asksaveasfilename(parent=self.root,defaultextension='.lml',filetypes=[('LML model','*.lml')])
        if not path: return
        try:
            export_model(self.predictor.bundle,path)
        except Exception as exc:
            messagebox.showerror('Export modelu',str(exc),parent=self.root)
            return
        messagebox.showinfo('Export modelu','Model byl uložen.',parent=self.root)

    # Nahrazení modelu importem jiného
    def replace_model(self,bundle):
        for widget in self.frame_widgets: widget.destroy()
        self.__init__(self.root,bundle)

    # Reakce na kliknutí na predikční tlačítko nebo stisknutí Enteru
    def predict(self):
        try:
            results=self.predictor.predict({c:v.get() for c,v in self.vars.items()})
        except Exception as e:
            messagebox.showerror('Predikce',str(e),parent=self.root)
            return

        self.result.config(text='\n'.join(f'{self.project.labels.get(c,c)}: {v:.6g}'
                                          if self.project.task=='regression'
                                          else f'{self.project.labels.get(c,c)}: {v} ({max(p for _,p in probs):.2%})' for c,(v,probs) in zip(self.project.outputs,results)))
        if self.calibration is not None:
            self.interval_results = results
            self.show_intervals()
        self.tree.delete(*self.tree.get_children())
        for c,(_,probs) in zip(self.project.outputs,results):
            for label,prob in probs:
                self.tree.insert('','end',values=(self.project.labels.get(c,c),label,f'{prob*100:.2f}'))


    def show_intervals(self, event=None):
        if self.interval_results is None:
            return
        i = self.interval_output.current()
        if i < 0:
            return
        prediction = self.interval_results[i][0]
        rows = draw_intervals(self.interval_ax, self.calibration, i, prediction)
        lines = []
        for level, low, high, coverage in rows:
            if low is None:
                lines.append(f'{level} %: nedostatek kalibračních dat')
            else:
                lines.append(f'{level} %: {low:.6g} až {high:.6g} '
                             f'| Pokrytí na testu: {coverage:.1%}')
        self.interval_text.configure(text='\n'.join(lines))
        self.interval_canvas.get_tk_widget().pack(fill='x', expand=True)
        self.interval_canvas.draw_idle()
