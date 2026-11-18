from pynput.keyboard import Listener, Key
class EscapeListener:
    def __init__(self):
        self.escape = False
        self.esc_pressing = False
        self.cmd_pressing = False
        self.__listener = Listener(
            on_press=lambda key: self.__handler(key, True),
            on_release=lambda key: self.__handler(key, False)
        )
    def __enter__(self):
        self.__listener.start()
        self.__listener.wait()
        return self
    def __exit__(self, exc_type, exc_value, traceback):
        self.__listener.stop()
    def __handler(self, key, pressing):
        if key == Key.esc:
            self.esc_pressing = pressing
        if key in (Key.cmd, Key.cmd_l, Key.cmd_r):
            self.cmd_pressing = pressing
        if self.esc_pressing and self.cmd_pressing:
            self.escape = True
