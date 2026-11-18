from pynput.keyboard import Listener, Key, KeyCode
from ..Enviroment import Enviroment
class KeyboardCapturer:
    KEY = {
        Enviroment.LEFT:Key.left,
        Enviroment.RIGHT:Key.right,
        Enviroment.ATTACK:KeyCode.from_char('z'),
        Enviroment.JUMP:Key.ctrl,
        Enviroment.PICKUP:Key.shift,
        Enviroment.POTION:KeyCode.from_char('a'),
        Enviroment.TELEPORT:KeyCode.from_char('f'),
    }
    def __init__(self):
        self.pressing = {self.KEY[action]: False for action in Enviroment.ACTION}
        self.pressed = self.pressing.copy()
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
        if key not in self.KEY.values():
            return
        self.pressing[key] = pressing
        if pressing:
            self.pressed[key] = True
    def act(self, enviroment, state):
        action = [self.pressed[self.KEY[action]] for action in Enviroment.ACTION]
        self.pressed = self.pressing.copy()
        return action
