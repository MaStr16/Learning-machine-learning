import tkinter as tk
from setup_window import SetupGUI
from training_window import TrainingGUI


def main():
    root = tk.Tk()

    def clear():
        for child in root.winfo_children():
            child.destroy()

    def show_setup():
        clear()
        root.protocol('WM_DELETE_WINDOW', root.destroy)
        root.minsize(1, 1)
        SetupGUI(root, start)

    def start(project):
        clear()
        TrainingGUI(root, project, on_back=show_setup)

    show_setup()
    root.mainloop()


if __name__ == '__main__':
    main()
