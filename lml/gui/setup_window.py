import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
from lml.gui.model_dialog import choose_model
from lml.gui.prediction_window import PredictionGUI
from lml.data.dataset import Project, load_data, clean

class SetupGUI:
    def __init__(self, root, on_continue):
        self.root, self.on_continue = root, on_continue
        self.data = None
        root.title('Learning Machine Learning – nový projekt')

        # Window dimensions
        width = 900
        height = 760

        # Screen dimensions
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()

        # Calculate the center position
        x = (screen_width - width) // 2
        y = (screen_height - height) // 2

        # Set window size and position
        root.geometry(f'{width}x{height}+{x}+{y}')

        f = ttk.Frame(root, padding=16); f.pack(fill='both', expand=True)
        self.path = tk.StringVar(); self.sheet = tk.StringVar(); self.sep = tk.StringVar(value='Auto'); self.decimal = tk.StringVar(value='.'); self.encoding = tk.StringVar(value='utf-8-sig')
        ttk.Label(f,text='1. Zdrojová data',font=('Segoe UI',14,'bold')).pack(anchor='w')
        r=ttk.Frame(f); r.pack(fill='x'); ttk.Entry(r,textvariable=self.path).pack(side='left',fill='x',expand=True); ttk.Button(r,text='Procházet…',command=self.browse).pack(side='left')
        r=ttk.Frame(f); r.pack(fill='x',pady=5)
        for label,var,values in [('List',self.sheet,[]),('CSV oddělovač',self.sep,['Auto',';',',','TAB']),('Desetinný znak',self.decimal,['.',',']),('Kódování',self.encoding,['utf-8-sig','cp1250','utf-8'])]:
            ttk.Label(r,text=label).pack(side='left'); w=ttk.Combobox(r,textvariable=var,values=values,width=12,state='readonly'); w.pack(side='left',padx=4)
            if label=='List': self.sheet_box=w
        ttk.Button(r,text='Načíst',command=self.load).pack(side='left')
        ttk.Button(f,text='Importovat natrénovaný model',command=lambda: choose_model(root,self.open_model)).pack(anchor='w',pady=4)
        self.info=ttk.Label(f,text='Vyber soubor.'); self.info.pack(anchor='w')
        ttk.Label(f,text='2. Vstupy a výstupy (Ctrl / Shift pro více sloupců)',font=('Segoe UI',14,'bold')).pack(anchor='w',pady=8)
        r=ttk.Frame(f); r.pack(fill='both',expand=True)
        self.lists=[]
        for title in ['Vstupy (X)','Výstupy (y)']:
            b=ttk.LabelFrame(r,text=title); b.pack(side='left',fill='both',expand=True,padx=4)
            l=tk.Listbox(b,selectmode='extended',exportselection=False,height=9); l.pack(side='left',fill='both',expand=True); s=ttk.Scrollbar(b,command=l.yview); s.pack(side='right',fill='y'); l.configure(yscrollcommand=s.set); self.lists.append(l)
        ttk.Label(f,text='3. Vzhled predikčního okna',font=('Segoe UI',14,'bold')).pack(anchor='w')
        self.names=[]
        for label,default in [('Název okna','Predikce'),('Hlavní nadpis','Predikce modelu'),('Text tlačítka','Vypočítat predikci')]:
            r=ttk.Frame(f); r.pack(fill='x',pady=3); ttk.Label(r,text=label,width=20).pack(side='left'); v=tk.StringVar(value=default); ttk.Entry(r,textvariable=v).pack(side='left',fill='x',expand=True); self.names.append(v)
        ttk.Button(f,text='Pokračovat – popisky sloupců',command=self.finish).pack(fill='x',pady=10)
    def open_model(self,bundle):
        window=tk.Toplevel(self.root)
        PredictionGUI(window,bundle)
    def browse(self):
        p=filedialog.askopenfilename(filetypes=[('Tabulková data','*.xlsx *.xls *.csv'),('Vše','*.*')]);
        if not p: return
        self.path.set(p); self.sheet.set(''); self.load()
    def load(self):
        try:
            p=self.path.get()
            if not p.lower().endswith('.csv'):
                with pd.ExcelFile(p) as x: sheets=x.sheet_names
                self.sheet_box.configure(values=sheets)
                if self.sheet.get() not in sheets: self.sheet.set(sheets[0])
            df=load_data(p,self.sheet.get() or 0,{'Auto':None,'TAB':'\t'}.get(self.sep.get(),self.sep.get()),self.decimal.get(),self.encoding.get())
            df.columns=df.columns.map(str); self.data=df
            for l in self.lists:
                l.delete(0,'end')
                for c in df.columns: l.insert('end',c)
            self.info.config(text=f'{len(df)} řádků | {len(df.columns)} sloupců')
        except Exception as e:
            self.data=None; messagebox.showerror('Načtení dat',str(e),parent=self.root)
    def finish(self):
        try:
            if self.data is None: raise ValueError('Nejprve načti data.')
            inputs,outputs=[[l.get(i) for i in l.curselection()] for l in self.lists]
            if not inputs or not outputs or set(inputs)&set(outputs): raise ValueError('Vyber neprázdné a nepřekrývající se vstupy a výstupy.')
            p=Project(self.data,inputs,outputs,None,*(v.get() for v in self.names),{})
            clean(p)
        except Exception as e: messagebox.showerror('Konfigurace',str(e),parent=self.root); return
        w=tk.Toplevel(self.root); w.title('Popisky sloupců'); w.geometry('520x500'); w.grab_set()
        canvas=tk.Canvas(w); canvas.pack(side='left',fill='both',expand=True); s=ttk.Scrollbar(w,command=canvas.yview); s.pack(side='right',fill='y'); canvas.configure(yscrollcommand=s.set)
        f=ttk.Frame(canvas,padding=12); canvas.create_window((0,0),window=f,anchor='nw'); f.bind('<Configure>',lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        vs={}
        for c in inputs+outputs:
            ttk.Label(f,text=c).pack(anchor='w'); vs[c]=tk.StringVar(value=c); ttk.Entry(f,textvariable=vs[c],width=45).pack(fill='x')
        def go():
            p.labels={c:v.get() or c for c,v in vs.items()}; w.destroy(); self.on_continue(p)
        ttk.Button(f,text='Potvrdit a pokračovat',command=go).pack(fill='x',pady=12)
