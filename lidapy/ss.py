from dataclasses import replace

from lidapy.utils import get_logger
from lidapy.sensors import Sensor, feature_detector
from lidapy.pam import PerceptualAssociativeMemory

logger = get_logger(__name__)

class SensoryMemory:
    """Runs each sensor's ventral and dorsal feature detectors on its reading.

    Args:
        sensors: :class:`~lidapy.sensors.Sensor` objects, run in list order.
    """

    def __init__(self, sensors: list[Sensor] = ()):
        self.logger = get_logger(self.__class__.__name__)
        self.sensors: dict[str, Sensor] = {}
        for sensor in sensors:
            if sensor.name in self.sensors:
                raise ValueError(f"Duplicate sensor name {sensor.name!r}")
            # wrap the detectors so each returns a list of Nodes
            self.sensors[sensor.name] = replace(sensor,
                                                ventral=[feature_detector(d) for d in sensor.ventral],
                                                dorsal=[feature_detector(d) for d in sensor.dorsal])
        if not self.sensors:
            self.logger.warning("No sensors provided. No sensory input will be received by the agent.")
        self.logger.debug(f"Initialized with sensors {list(self.sensors)}")

    def process(self, sensory_stimuli):
        """Run every sensor's detectors on the stimuli.

        Returns:
            tuple[list, list]: ``(ventral_nodes, dorsal_nodes)``.
        """
        self.logger.debug(f"Processing sensory stimuli: {sensory_stimuli}")
        ventral, dorsal = [], []
        for sensor in self.sensors.values():
            for detector in sensor.ventral:
                ventral.extend(detector(sensory_stimuli))
            for detector in sensor.dorsal:
                dorsal.extend(detector(sensory_stimuli))
        self.logger.info(f"Processed sensory stimuli into {len(ventral)} ventral and {len(dorsal)} dorsal nodes")
        return ventral, dorsal


class SensorySystem:
    def __init__(self, pam :PerceptualAssociativeMemory=None, 
                 sensory_memory :SensoryMemory=SensoryMemory()): # type: ignore
        self.logger = get_logger(self.__class__.__name__)
        self.sensory_memory = sensory_memory
        self.dorsal_update = []
        self.pam = pam
        self.logger.debug("Initialized Sensory System")

    def process(self, input):
        self.logger.debug("Processing input through sensory system")
        nodes, self.dorsal_update = self.sensory_memory.process(input)
        if self.pam is not None:
            associated_nodes = self.pam.cue(nodes)
            nodes.extend(associated_nodes)
        self.logger.info(f"Processed input into {len(nodes)} nodes")
        return nodes

    def receive_broadcast(self, coalition):
        self.logger.debug(f"Receiving broadcast from coalition: {coalition}")
        self.pam.receive_broadcast(coalition)
        self.logger.info("Broadcast received and processed")