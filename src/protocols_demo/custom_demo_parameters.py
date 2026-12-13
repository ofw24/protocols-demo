'''
Custom parameters for example time Rabi operation
'''

import logging
from dataclasses import dataclass, field
from labcore.protocols.base import ProtocolParameterBase
from instrumentserver.helpers import nestedAttributeFromString

'''
Below, I'm defining some standard names for referencing the abstract parameter.
Different FPGAs have different standards, so we need to make sure that the correct path
is provided regardless of which electronics are in use.
'''

@dataclass
class StartTime(ProtocolParameterBase):
    name: str = field(default="start_time", init=False)
    description: str = field(default="start time for time rabi", init=False)

    def _dummy_getter(self):
        active_qubit = nestedAttributeFromString(self.params, "active.qubit")()
        return nestedAttributeFromString(self.params, f"{active_qubit}.scripts.time_rabi.start_t")()
    def _dummy_setter(self, value):
        active_qubit = nestedAttributeFromString(self.params, "active.qubit")()
        return nestedAttributeFromString(self.params, f"{active_qubit}.scripts.time_rabi.start_t")(value)

    def _qick_getter(self):
        return super()._qick_getter()
    def _qick_setter(self, value):
        return super()._qick_setter(value)
    
    def _opx_getter(self):
        return super()._opx_getter()
    def _opx_setter(self, value):
        return super()._opx_setter(value)

@dataclass
class EndTime(ProtocolParameterBase):
    name: str = field(default="end_time", init=False)
    description: str = field(default="end time for time rabi", init=False)

    def _dummy_getter(self):
        active_qubit = nestedAttributeFromString(self.params, "active.qubit")()
        return nestedAttributeFromString(self.params, f"{active_qubit}.scripts.time_rabi.end_t")()
    def _dummy_setter(self, value):
        active_qubit = nestedAttributeFromString(self.params, "active.qubit")()
        return nestedAttributeFromString(self.params, f"{active_qubit}.scripts.time_rabi.end_t")(value)

    def _qick_getter(self):
        return super()._qick_getter()
    def _qick_setter(self, value):
        return super()._qick_setter(value)
    
    def _opx_getter(self):
        return super()._opx_getter()
    def _opx_setter(self, value):
        return super()._opx_setter(value)

@dataclass
class TimeSteps(ProtocolParameterBase):
    name: str = field(default="time_steps", init=False)
    description: str = field(default="number of time steps for time rabi", init=False)

    def _dummy_getter(self):
        active_qubit = nestedAttributeFromString(self.params, "active.qubit")()
        return nestedAttributeFromString(self.params, f"{active_qubit}.scripts.time_rabi.steps")()
    def _dummy_setter(self, value):
        active_qubit = nestedAttributeFromString(self.params, "active.qubit")()
        return nestedAttributeFromString(self.params, f"{active_qubit}.scripts.time_rabi.steps")(value)

    def _qick_getter(self):
        return super()._qick_getter()
    def _qick_setter(self, value):
        return super()._qick_setter(value)
    
    def _opx_getter(self):
        return super()._opx_getter()
    def _opx_setter(self, value):
        return super()._opx_setter(value)

@dataclass
class PiLength(ProtocolParameterBase):
    name: str = field(default="pi_length", init=False)
    description: str = field(default="length of pi pulse", init=False)

    def _dummy_getter(self):
        active_qubit = nestedAttributeFromString(self.params, "active.qubit")()
        return nestedAttributeFromString(self.params, f"{active_qubit}.pulses.pi.len")()
    def _dummy_setter(self, value):
        active_qubit = nestedAttributeFromString(self.params, "active.qubit")()
        return nestedAttributeFromString(self.params, f"{active_qubit}.pulses.pi.len")(value)

    def _qick_getter(self):
        return super()._qick_getter()
    def _qick_setter(self, value):
        return super()._qick_setter(value)
    
    def _opx_getter(self):
        return super()._opx_getter()
    def _opx_setter(self, value):
        return super()._opx_setter(value)
    
