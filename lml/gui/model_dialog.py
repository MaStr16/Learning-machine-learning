import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from lml.storage.model_io import import_model, rename_model


def choose_model(root, on_import):

    # Výběr a načtení modelu
    path = filedialog.askopenfilename(parent=root, filetypes=[('LML model','*.lml'),('Vše','*.*')])
    if not path:
        return

    # Bezpečnostní upozornění
    if not messagebox.askyesno('Důvěryhodný model', 'Model může obsahovat spustitelný kód. Načítej pouze soubory z důvěryhodných zdrojů. Důvěřuješ tomuto souboru?', parent=root): return

    # Načtení modelu
    try:
        bundle = import_model(path)
    except Exception as exc:
        messagebox.showerror('Import modelu', str(exc), parent=root); return

    # Získání modelu Project (viz dataset.py)
    project = bundle['project']

    # Dialogové okno
    w = tk.Toplevel(root)
    w.title('Popisky importovaného modelu')
    w.geometry('540x550')
    w.transient(root)
    w.grab_set()
    canvas = tk.Canvas(w)
    canvas.pack(
        side='left',
        fill='both',
        expand=True
    )

    # Posuvník
    scroll = ttk.Scrollbar(w,command=canvas.yview)
    scroll.pack(side='right',fill='y')
    canvas.configure(yscrollcommand=scroll.set)

    # Kontejner formuláře
    f = ttk.Frame(canvas,padding=12); item=canvas.create_window((0,0),window=f,anchor='nw')
    f.bind('<Configure>',lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
    canvas.bind('<Configure>',lambda e: canvas.itemconfigure(item,width=e.width))

    # Vytvoření formuláře pro vstupy a výstupy
    labels={}
    names=[]

    for title, columns in [('Vstupy',project.inputs),('Výstupy',project.outputs)]:
        # Vytvoření nadpisu skupiny
        ttk.Label(f,text=title,font=('Segoe UI',14,'bold')).pack(anchor='w',pady=8)
        for c in columns:
            # Vytvoření pole pro konkrétní sloupec
            ttk.Label(f,text=c).pack(anchor='w')
            v=tk.StringVar(master=w,value=project.labels.get(c,c))
            labels[c]=v
            ttk.Entry(f,textvariable=v).pack(fill='x')

    # Vytvoření formuláře pro vzhled predikční aplikace
    for title,value in [('Název okna',project.title),
                        ('Hlavní nadpis',project.heading),
                        ('Text tlačítka',project.button)]:
        ttk.Label(f,text=title).pack(anchor='w',pady=(8,0))
        v=tk.StringVar(master=w,value=value); names.append(v)
        ttk.Entry(f,textvariable=v).pack(fill='x')

    # Potvrzení importu modelu
    def confirm():
        result=rename_model(bundle,{c:v.get() for c,v in labels.items()},*(v.get() for v in names))
        w.destroy(); on_import(result)

    # Ovládací tlačítka
    ttk.Button(f,text='Otevřít model',command=confirm).pack(fill='x',pady=10)
    ttk.Button(f,text='Zrušit',command=w.destroy).pack(fill='x')
