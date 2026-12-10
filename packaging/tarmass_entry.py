"""PyInstaller entry script: the installed app starts here.

TarMass.exe (no console) opens the app; tarmass-cli.exe (console) runs ``tarmass-cli --version`` and
``tarmass-cli selftest [check ...]``, and without arguments also opens the app."""
import multiprocessing
import sys


def main():
    args = sys.argv[1:]
    if args[:1] == ["--version"]:
        from version import VERSION
        print(VERSION)
        return 0
    if args[:1] == ["selftest"]:
        import selftest
        return selftest.main(args[1:])
    # the splash screen first: importing the app (PyTorch, the models) takes 10-20 s
    from gui.splash import create_app, show_splash
    from version import VERSION
    splash = show_splash(create_app(), VERSION)
    import run_gui_app
    return run_gui_app.main(splash)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
