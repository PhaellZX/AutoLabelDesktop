import sys
from PySide6.QtWidgets import QApplication
from ui.main_window import MainWindow

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
    QApplication.setWindowIcon(QIcon(icon_path))

if __name__ == "__main__":
    main()