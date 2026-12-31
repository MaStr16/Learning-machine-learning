import tkinter as tk
from tkinter import ttk, messagebox
from threading import Thread
from queue import Queue, Empty
import math
from dataclasses import replace
from lml.data.dataset import clean
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from lml.network import trainer
from lml.network.calibration import DEFAULT_CALIBRATION_SIZE
from lml.gui.prediction_window import PredictionGUI
from lml.gui.training_detail import TrainingDetail
from lml.visualization.network_preview import architecture, draw_network


TASK_TYPES = {
    "Klasifikace": "classification",
    "Regrese": "regression",
}


class TrainingGUI:
    def __init__(self, root, project, on_back=None):
        self.on_back = on_back
        self.poll_job = None
        self.active = True
        self.project = project
        self.root = root
        root.title('Learning Machine Learning')
        root.geometry('1050x720')
        root.minsize(850, 620)
        self.events = Queue()
        self.running = False
        self.prediction_window = None
        self.detail = None
        self.preview_job = None
        self.layer_vars = []
        self.losses = []
        self.widgets = []
        self.vars = {}
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)
        left = ttk.Frame(root, padding=16)
        left.grid(row=0, column=0, sticky='ns')
        right = ttk.Frame(root, padding=16)
        right.grid(row=0, column=1, sticky='nsew')
        ttk.Label(left, text='Nastavení neuronové sítě', font=('Segoe UI', 16, 'bold')).pack(anchor='w', pady=(0,12))
        architecture = ttk.LabelFrame(left, text='Architektura', padding=10)
        architecture.pack(fill='x')
        self.count = tk.StringVar(value=str(len(trainer.HIDDEN_LAYERS)))
        ttk.Label(architecture, text='Počet skrytých vrstev').grid(row=0,column=0,sticky='w')
        count_box = ttk.Combobox(architecture, textvariable=self.count, values=list(range(9)), state='readonly', width=8)
        count_box.grid(row=0,column=1,sticky='ew')
        count_box.bind('<<ComboboxSelected>>', lambda e: self.build_layers())
        self.widgets.append((count_box,'readonly'))
        self.layer_frame = ttk.Frame(architecture)
        self.layer_frame.grid(row=1,column=0,columnspan=2,sticky='ew')
        self.build_layers(trainer.HIDDEN_LAYERS)
        self.field(architecture, 2, 'Aktivační funkce', 'activation_function', trainer.ACTIVATION_FUNCTION, trainer.activation_functions)
        training = ttk.LabelFrame(left, text='Trénování', padding=10)
        training.pack(fill='x', pady=8)
        self.field(training,0,'Počet epoch','epochs',trainer.EPOCHS)
        self.field(training,1,'Learning rate','learning_rate',trainer.LEARNING_RATE)
        self.field(training,2,'Optimalizátor','optimizer',trainer.OPTIMIZER,trainer.optimizers)
        # Typ úlohy volí uživatel, nikoliv heuristika nad datasetem.
        self.task_box = self.field(training,3,'Typ úlohy','task','', list(TASK_TYPES))
        self.loss_box = self.field(training,4,'Ztrátová funkce','loss_function','', [])
        self.task_box.bind('<<ComboboxSelected>>', self.update_loss_choices)
        data = ttk.LabelFrame(left,text='Data a náhodné seedy',padding=10)
        data.pack(fill='x')
        self.test = tk.DoubleVar(value=trainer.TEST_SIZE*100)
        self.split_label = ttk.Label(data)
        self.split_label.pack(anchor='w')
        scale = ttk.Scale(data,from_=1,to=99,variable=self.test,command=self.update_split)
        scale.pack(fill='x')
        self.widgets.append((scale,'normal'))
        self.calibration_enabled = tk.BooleanVar(value=True)
        self.calibration_percent = tk.StringVar(value=str(round(DEFAULT_CALIBRATION_SIZE * 100)))
        self.calibration_frame = ttk.Frame(data)
        self.calibration_check = ttk.Checkbutton(
            self.calibration_frame, text='Počítat predikční intervaly',
            variable=self.calibration_enabled)
        self.calibration_check.pack(anchor='w')
        calibration_row = ttk.Frame(self.calibration_frame)
        calibration_row.pack(fill='x')
        ttk.Label(calibration_row, text='Kalibrační data (%)').pack(side='left')
        self.calibration_entry = ttk.Entry(calibration_row, textvariable=self.calibration_percent, width=6)
        self.calibration_entry.pack(side='right')
        self.seeds = seeds = ttk.Frame(data)
        seeds.pack(fill='x')
        self.vars['task'].trace_add('write', self.update_calibration_controls)
        self.calibration_enabled.trace_add('write', self.update_calibration_controls)
        self.calibration_percent.trace_add('write', self.update_calibration_controls)
        self.update_calibration_controls()
        self.field(seeds,0,'Seed vah a biasů','random_seed_1',trainer.RANDOM_SEED_1)
        self.field(seeds,1,'Seed rozdělení dat','random_seed_2',trainer.RANDOM_SEED_2)
        self.start = ttk.Button(left,text='Spustit trénování',command=self.start_training)
        self.start.pack(fill='x',pady=12)
        self.back = ttk.Button(left, text='Zpět na výběr dat', command=self.go_back)
        self.back.pack(fill='x')
        if on_back is None:
            self.back.configure(state='disabled')
        self.status = ttk.Label(right,text='Připraveno k trénování',font=('Segoe UI',14,'bold'))
        self.status.pack(anchor='w')
        self.progress = ttk.Progressbar(right,mode='determinate')
        self.progress.pack(fill='x',pady=10)
        self.result = ttk.Label(right,text='Metrika: —   |   Test loss: —')
        self.result.pack(anchor='w')
        ttk.Button(right, text='Detail trénování', command=self.show_detail).pack(anchor='w', pady=5)
        self.figure = Figure(figsize=(6,4),dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.line = None
        self.canvas = FigureCanvasTkAgg(self.figure,master=right)
        self.canvas.get_tk_widget().pack(fill='both',expand=True)
        for key in ('activation_function', 'task', 'random_seed_2'):
            self.vars[key].trace_add('write', self.schedule_preview)
        self.test.trace_add('write', self.schedule_preview)
        self.show_preview()
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.poll_job = root.after(100,self.poll)

    def field(self, parent, row, label, key, default, choices=None):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', pady=3, padx=(0, 8))
        var = tk.StringVar(value=str(default))
        self.vars[key] = var
        if choices is None:
            widget = ttk.Entry(parent, textvariable=var, width=20)
            state = 'normal'
        else:
            widget = ttk.Combobox(parent, textvariable=var, values=list(choices), state='readonly', width=18)
            state = 'readonly'
        widget.grid(row=row, column=1, sticky='ew', pady=3)
        self.widgets.append((widget, state))
        return widget

    def get_task(self):
        return TASK_TYPES.get(self.vars['task'].get(), '')

    def update_loss_choices(self, event=None):
        # Při změně úlohy nastavíme kompatibilní výchozí loss.
        task = self.get_task()
        choices = (trainer.CLASSIFICATION_LOSSES if task == 'classification'
                   else trainer.REGRESSION_LOSSES if task == 'regression' else ())
        self.loss_box.configure(values=choices)
        self.vars['loss_function'].set(trainer.LOSS_FUNCTION if task == 'classification'
                                       else 'MSELoss' if task == 'regression' else '')

    def build_layers(self, defaults=None):
        old = [v.get() for v in self.layer_vars] if defaults is None else list(defaults)
        for widget in self.layer_frame.winfo_children():
            widget.destroy()
        self.layer_vars = []
        self.layer_entries = []
        for i in range(int(self.count.get())):
            var = tk.StringVar(value=str(old[i] if i < len(old) else 8))
            self.layer_vars.append(var)
            var.trace_add('write', self.schedule_preview)
            ttk.Label(self.layer_frame, text=f'Neurony – vrstva {i + 1}').grid(row=i, column=0, sticky='w')
            entry = ttk.Entry(self.layer_frame, textvariable=var, width=10)
            entry.grid(row=i, column=1, pady=2)
            self.layer_entries.append(entry)
        self.schedule_preview()

    def schedule_preview(self, *args):
        # Během inicializace a trénování graf nepřekreslujeme.
        if not self.active or not hasattr(self, 'canvas') or self.running:
            return
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
        self.preview_job = self.root.after(250, self.show_preview)

    def show_preview(self):
        self.preview_job = None
        if not self.active or self.running:
            return
        try:
            layers = architecture(self.project, [int(v.get()) for v in self.layer_vars],
                                  self.get_task() or None,
                                  round(self.test.get()) / 100,
                                  int(self.vars['random_seed_2'].get()),
                                  self.calibration_size())
            draw_network(self.ax, layers, self.get_task(),
                         self.vars['activation_function'].get())
        except (ValueError, KeyError) as exc:
            self.ax.clear()
            self.ax.set_axis_off()
            self.ax.text(.5, .5, str(exc), ha='center', va='center',
                         wrap=True, transform=self.ax.transAxes)
        self.canvas.draw_idle()

    def calibration_size(self):
        if self.get_task() != 'regression' or not self.calibration_enabled.get():
            return 0.0
        try:
            percent = float(self.calibration_percent.get().replace(',', '.'))
        except ValueError as exc:
            raise ValueError('Zadej platný kalibrační podíl v procentech.') from exc
        if not math.isfinite(percent) or not 0 < percent < 100:
            raise ValueError('Kalibrační podíl musí být mezi 0 a 100 %.')
        return percent / 100

    def update_calibration_controls(self, *args):
        if self.get_task() == 'regression':
            self.calibration_frame.pack(fill='x', before=self.seeds, pady=(3, 0))
        else:
            self.calibration_frame.pack_forget()
        self.calibration_check.configure(state='disabled' if self.running else 'normal')
        self.calibration_entry.configure(
            state='disabled' if self.running or not self.calibration_enabled.get() else 'normal')
        self.update_split()
        self.schedule_preview()

    def update_split(self, *args):
        n = round(self.test.get())
        try:
            cal = self.calibration_size() * 100
            if n + cal >= 100:
                raise ValueError
            text = f'Trénovací: {100 - n - cal:g} % | Testovací: {n} %'
            if cal:
                text += f' | Kalibrační: {cal:g} %'
        except ValueError:
            text = 'Neplatné rozdělení dat – uprav podíly.'
        self.split_label.config(text=text)

    def settings(self):
        v = {k: x.get() for k, x in self.vars.items()}
        v['task'] = self.get_task()
        if v['task'] not in ('classification', 'regression'):
            raise ValueError('Vyber klasifikaci nebo regresi.')
        v['hidden_layers'] = [int(x.get()) for x in self.layer_vars]
        for k in ('epochs', 'random_seed_1', 'random_seed_2'):
            v[k] = int(v[k])
        v['learning_rate'] = float(v['learning_rate'].replace(',', '.'))
        v['test_size'] = round(self.test.get()) / 100
        v['calibration_size'] = self.calibration_size()
        if v['test_size'] + v['calibration_size'] >= 1:
            raise ValueError('Pro trénování musí zbýt část dat.')
        if not all(1 <= n <= 1024 for n in v['hidden_layers']):
            raise ValueError('Každá vrstva musí mít 1 až 1024 neuronů.')
        if not 1 <= v['epochs'] <= 100000:
            raise ValueError('Počet epoch musí být 1 až 100000.')
        if not math.isfinite(v['learning_rate']) or v['learning_rate'] <= 0:
            raise ValueError('Learning rate musí být kladné konečné číslo.')
        if not all(0 <= v[k] < 2 ** 32 for k in ('random_seed_1', 'random_seed_2')):
            raise ValueError('Seed musí být mezi 0 a 4294967295.')
        return v

    def set_running(self, running):
        self.running = running
        for widget, state in self.widgets:
            widget.configure(state='disabled' if running else state)
        for widget in self.layer_entries:
            widget.configure(state='disabled' if running else 'normal')
        self.start.configure(state='disabled' if running else 'normal')
        self.back.configure(state='disabled' if running or self.on_back is None else 'normal')
        self.calibration_check.configure(state='disabled' if running else 'normal')
        self.calibration_entry.configure(
            state='disabled' if running or not self.calibration_enabled.get() else 'normal')

    def start_training(self):
        try:
            settings = self.settings()
            # Samostatná konfigurace pro tento běh, bez změny starého modelu.
            project = replace(self.project, task=settings.pop('task'))
            clean(project)
        except (ValueError, KeyError) as e:
            messagebox.showerror('Neplatné nastavení', str(e))
            return
        if self.prediction_window is not None and self.prediction_window.winfo_exists():
            self.prediction_window.destroy()
        if self.detail is not None and self.detail.window.winfo_exists():
            self.detail.window.destroy()
        self.detail = TrainingDetail(self.root, settings["epochs"], project)
        self.set_running(True)
        self.losses = []
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
            self.preview_job = None
        self.ax.clear()
        self.ax.set_axis_on()
        self.ax.set_xlabel('Epocha')
        self.line, = self.ax.plot([], [])
        self.ax.set_ylabel(settings['loss_function'])
        self.canvas.draw_idle()
        self.progress.configure(value=0, maximum=settings['epochs'])
        self.status.config(text='Trénování…')
        self.result.config(text='Metrika: —   |   Test loss: —')
        Thread(target=self.worker, args=(project, settings), daemon=True).start()

    def worker(self, project, settings):
        try:
            result = trainer.train(project, **settings, show_plot=False,
                                   progress_callback=lambda e, n, l: self.events.put(('progress', e, n, l)))
            self.events.put(('done', result))
        except Exception as e:
            self.events.put(('error', str(e)))

    def poll(self):
        self.poll_job = None
        if not self.active:
            return
        changed = False
        try:
            for _ in range(2000):
                event = self.events.get_nowait()
                if event[0] == 'progress':
                    _, epoch, total, loss = event
                    self.losses.append(loss)
                    self.detail.add_epoch(epoch, loss)
                    self.progress.configure(value=epoch)
                    self.status.config(text=f'Epocha {epoch}/{total} | Loss: {loss:.5f}')
                    changed = True
                elif event[0] == 'done':
                    result = event[1]
                    self.status.config(text='Trénování dokončeno – model uložen')
                    self.result.config(
                        text=f"{result['metric']}   |   Test loss: {result['test_loss']:.5f}")
                    self.set_running(False)
                    self.detail.finish(result)
                    self.open_prediction(result['bundle'])
                elif event[0] == 'error':
                    self.detail.status.config(text='Trénování selhalo: ' + event[1])
                    self.status.config(text='Trénování selhalo')
                    self.set_running(False)
                    messagebox.showerror('Chyba trénování', event[1])
        except Empty:
            pass
        if changed:
            self.line.set_data(range(1, len(self.losses) + 1), self.losses)
            self.ax.relim()
            self.ax.autoscale_view()
            self.canvas.draw_idle()
        if self.active:
            self.poll_job = self.root.after(100, self.poll)

    def show_detail(self):
        if self.detail is not None:
            self.detail.window.deiconify()
            self.detail.window.lift()

    def open_prediction(self, bundle):
        window = tk.Toplevel(self.root)
        try:
            PredictionGUI(window, bundle)
        except Exception as exc:
            window.destroy()
            messagebox.showerror("Chyba načtení modelu", str(exc), parent=self.root)
            return
        self.prediction_window = window

    def dispose(self):
        # Zastavíme callbacky staré obrazovky před zničením widgetů.
        self.active = False
        for name in ('poll_job', 'preview_job'):
            job = getattr(self, name)
            if job is not None:
                self.root.after_cancel(job)
                setattr(self, name, None)
        for window in (self.prediction_window,
                       self.detail.window if self.detail is not None else None):
            if window is not None and window.winfo_exists():
                window.destroy()

    def go_back(self):
        if self.running or not self.active or self.on_back is None:
            return
        self.dispose()
        self.on_back()

    def close(self):
        if self.running:
            messagebox.showinfo('Trénování', 'Počkej na dokončení trénování.')
        else:
            self.dispose()
            self.root.destroy()

if __name__ == '__main__':
    from main import main
    main()
