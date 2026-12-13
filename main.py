import tkinter as tk
from class_setup import SetupGUI
from class_gui import TrainingGUI

def main():
    root=tk.Tk()
    def start(project):
        for child in root.winfo_children(): child.destroy()
        TrainingGUI(root,project)
    SetupGUI(root,start)
    root.mainloop()

if __name__=='__main__': main()
