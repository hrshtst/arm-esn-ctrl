Learning Discrete and Rhythmic Robot Movements from Demonstration with Closed-Loop Reservoir Neural Attractors

Hiroshi Atsuta¹, Yuji Kawai¹, Minoru Asada¹ ² ³

¹ Symbiotic Intelligent Systems Research Center, Institute for Open and Transdisciplinary Research Initiatives, The University of Osaka, Japan
² International Professional University of Technology in Osaka, Japan
³ Chubu University Academy of Emerging Sciences, Japan

Learning from demonstration teaches robots movements by human demonstration; the movements should also work from new postures and under disturbances [1]. A common approach models each movement as an attractor of a dynamical system: a point attractor for discrete movements such as reaching [2], [3], or a limit cycle for rhythmic ones [2]. These model-based methods need a model for each kind of movement and a hand-written switch between them. This study instead asks whether reservoir computing, a recurrent neural network approach that trains only a linear output layer [4], can learn both kinds and the switch from a few demonstrations.

The framework uses an echo state network with fixed random recurrent connections. The robot's control loop consists of the network and a joint PD tracker: the network receives the arm's current joint angles and a context signal that selects the task, and outputs the next joint reference for the tracker. The network and the arm thus form one closed-loop system, whose attractors are called here closed-loop neural attractors. The framework was tested on a simulated two-link arm with hand-given demonstrations and network configurations tuned for each task. The tasks were reaching one target, reaching one of three targets selected by context, drawing an ellipse repeatedly, and switching between reaching and drawing in one network.

Trained on a few demonstrations (one for the ellipse), the network performed each task. Because it reads the arm's current state, the arm reached the target or joined the ellipse from postures unseen in training, recovered from pushes and a held hand, and followed every change of context, even between reaching and drawing, which no demonstration showed. Analysis of the closed loop found a point attractor at each target and a limit cycle along the ellipse. Closed-loop neural attractors thus let one kind of network learn discrete and rhythmic movements and the switch between them, without a model designed for each kind.

References

[1] B. D. Argall, S. Chernova, M. Veloso, B. Browning, “A survey of robot learning from demonstration” Robotics and Autonomous Systems. 57, 469–483 (2009).
[2] A. J. Ijspeert, J. Nakanishi, H. Hoffmann, P. Pastor, S. Schaal, “Dynamical movement primitives: Learning attractor models for motor behaviors” Neural Computation. 25, 328–373 (2013).
[3] S. M. Khansari-Zadeh, A. Billard, “Learning stable nonlinear dynamical systems with Gaussian mixture models” IEEE Transactions on Robotics. 27, 943–957 (2011).
[4] H. Jaeger, H. Haas, “Harnessing nonlinearity: Predicting chaotic systems and saving energy in wireless communication” Science. 304, 78–80 (2004).
