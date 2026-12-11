"""Right-click menu for the state machine in RViz (interactive marker).

A small blue ball above the robot (over the state machine's own white state
text). Right-click it (with RViz's Interact tool, the default) for:
    Start / Cancel / Release (handoff)      -> /state_machine/start, cancel, release
    Approach mode > servo / staged / direct -> sets the approach_mode parameter
                                               (between runs; used from the next start)
RViz display: InteractiveMarkers, namespace /state_machine_menu (in mission.rviz).

    ros2 run mobile_manipulation state_machine_menu
"""

import time

import rclpy
from interactive_markers import InteractiveMarkerServer, MenuHandler
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_srvs.srv import Trigger
from visualization_msgs.msg import InteractiveMarker, InteractiveMarkerControl, Marker

MODES = ("servo", "staged", "direct")
NAME = "state_machine"


class StateMachineMenu(Node):
    def __init__(self):
        super().__init__("state_machine_menu")
        p = self.declare_parameter
        ns = p("state_machine", "/state_machine").value.rstrip("/")
        self.frame = p("frame", "base_footprint").value
        self.height = float(p("height", 0.75).value)  # m above the frame (state text: 0.5)
        self.note_sec = float(p("note_sec", 6.0).value)  # how long a reply stays shown

        self._note, self._note_until = "", 0.0
        self._mode = None

        self._triggers = {n: self.create_client(Trigger, f"{ns}/{n}")
                          for n in ("start", "cancel", "release")}
        self._set_cli = self.create_client(SetParameters, f"{ns}/set_parameters")
        self._get_cli = self.create_client(GetParameters, f"{ns}/get_parameters")

        self.server = InteractiveMarkerServer(self, "state_machine_menu")
        self.menu = MenuHandler()
        for title, srv in (("Start", "start"), ("Cancel", "cancel"),
                           ("Release (handoff)", "release")):
            self.menu.insert(title, callback=lambda fb, s=srv: self._call(s))
        sub = self.menu.insert("Approach mode")
        self._mode_entries = {}
        for m in MODES:
            h = self.menu.insert(m, parent=sub, callback=lambda fb, m=m: self._set_mode(m))
            self.menu.setCheckState(h, MenuHandler.UNCHECKED)
            self._mode_entries[m] = h
        self._redraw()
        self.create_timer(1.0, self._poll)  # expire notes, fetch approach_mode once

    # ------------------------------------------------------------- drawing
    def _redraw(self):
        im = InteractiveMarker()
        im.header.frame_id = self.frame
        im.name = NAME
        im.scale = 0.25
        im.pose.position.z = self.height
        im.pose.orientation.w = 1.0

        button = Marker(type=Marker.SPHERE)  # the thing to right-click
        button.scale.x = button.scale.y = button.scale.z = 0.06
        button.color.r, button.color.g, button.color.b, button.color.a = 0.2, 0.6, 1.0, 0.9
        button.pose.orientation.w = 1.0
        markers = [button]

        # No permanent label (the mode is the menu's checkmark); a command's reply
        # shows just above the ball for note_sec.
        if self._note and time.monotonic() < self._note_until:
            text = Marker(type=Marker.TEXT_VIEW_FACING)
            text.scale.z = 0.05
            text.color.r, text.color.g, text.color.b, text.color.a = 0.6, 0.85, 1.0, 1.0
            text.text = self._note
            text.pose.position.z = 0.07
            text.pose.orientation.w = 1.0
            markers.append(text)

        ctrl = InteractiveMarkerControl()
        ctrl.interaction_mode = InteractiveMarkerControl.MENU
        ctrl.always_visible = True
        ctrl.markers = markers
        im.controls.append(ctrl)

        self.server.insert(im)
        self.menu.apply(self.server, NAME)
        self.server.applyChanges()

    def _show(self, note):
        self.get_logger().info(note)
        self._note, self._note_until = note, time.monotonic() + self.note_sec
        self._redraw()

    # ------------------------------------------------------------- state machine
    def _call(self, name):
        cli = self._triggers[name]
        if not cli.service_is_ready():
            self._show(f"{name}: /state_machine not running")
            return
        fut = cli.call_async(Trigger.Request())
        fut.add_done_callback(lambda f: self._show(
            f"{name}: {f.result().message}" if f.result() is not None else f"{name}: no reply"))

    def _set_mode(self, mode):
        if not self._set_cli.service_is_ready():
            self._show("approach mode: /state_machine not running")
            return
        req = SetParameters.Request(parameters=[Parameter(
            name="approach_mode",
            value=ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=mode))])

        def done(f):
            r = f.result()
            if r is not None and r.results and r.results[0].successful:
                self._set_checked(mode)
                self._show(f"approach mode -> {mode} (next start)")
            else:
                why = r.results[0].reason if r is not None and r.results else "no reply"
                self._show(f"approach mode not changed: {why}")
        self._set_cli.call_async(req).add_done_callback(done)

    def _set_checked(self, mode):
        self._mode = mode
        for m, h in self._mode_entries.items():
            self.menu.setCheckState(h, MenuHandler.CHECKED if m == mode else MenuHandler.UNCHECKED)
        self.menu.reApply(self.server)
        self._redraw()

    def _poll(self):
        if self._note and time.monotonic() >= self._note_until:
            self._note = ""
            self._redraw()
        if self._mode is None and self._get_cli.service_is_ready():
            def got(f):
                r = f.result()
                if r is not None and r.values and r.values[0].string_value in MODES:
                    self._set_checked(r.values[0].string_value)
                else:
                    self._mode = None  # ask again on the next poll
            self._mode = ""  # one request in flight; "" = asked, not known yet
            self._get_cli.call_async(GetParameters.Request(names=["approach_mode"])) \
                .add_done_callback(got)


def main(args=None):
    rclpy.init(args=args)
    node = StateMachineMenu()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
