Learning Discrete and Rhythmic Robot Movements from Demonstration with Closed-Loop Reservoir Neural Attractors

Hiroshi Atsuta¹, Yuji Kawai¹, Minoru Asada¹ ² ³

¹ Symbiotic Intelligent Systems Research Center, Institute for Open and Transdisciplinary Research Initiatives, The University of Osaka, Japan
² International Professional University of Technology in Osaka, Japan
³ Chubu University Academy of Emerging Sciences, Japan

Movements learned from demonstration must work from unseen postures and under disturbances [1]. Many tasks also combine discrete movements, such as reaching, with rhythmic ones. Model-based methods represent a discrete movement as a point attractor [2], [3] and a rhythmic movement as a limit cycle [2]. Each kind needs its own model and a hand-written switch. Reservoir computing trains only the linear output layer of a recurrent neural network with fixed random connections. Such networks reproduce complex dynamics from data [4]. This study asks whether one such network can learn both kinds and the switch from a few demonstrations.

The control loop of the proposed framework contains an echo state network and a joint PD tracker. At each step, the network receives the arm's current joint angles and a context signal that selects the task. It outputs the next joint reference, which the tracker follows. The network and the arm thus form one closed-loop system. Its attractors, learned from demonstration, are called here closed-loop neural attractors. This study tested the framework on a simulated two-link arm with hand-given demonstrations. Each task had its own network configuration. The four tasks were reaching one target, reaching one of three targets selected by context, drawing an ellipse repeatedly, and switching between reaching and drawing in one network.

Each network learned its task from a few demonstrations, the ellipse from one. Because the network reads the arm's current state, the arm reached the target or joined the ellipse from postures unseen in training. It returned to its movement after pushes and after its hand was held. It followed every change of context, including switches between reaching and drawing that no demonstration showed. Analysis of the closed loop found a point attractor at each target and a limit cycle along the ellipse. One kind of network thus learns discrete and rhythmic movements and the switch between them as closed-loop neural attractors.

References

[1] B. D. Argall, S. Chernova, M. Veloso, B. Browning, “A survey of robot learning from demonstration” Robotics and Autonomous Systems. 57, 469–483 (2009).
[2] A. J. Ijspeert, J. Nakanishi, H. Hoffmann, P. Pastor, S. Schaal, “Dynamical movement primitives: Learning attractor models for motor behaviors” Neural Computation. 25, 328–373 (2013).
[3] S. M. Khansari-Zadeh, A. Billard, “Learning stable nonlinear dynamical systems with Gaussian mixture models” IEEE Transactions on Robotics. 27, 943–957 (2011).
[4] H. Jaeger, H. Haas, “Harnessing nonlinearity: Predicting chaotic systems and saving energy in wireless communication” Science. 304, 78–80 (2004).
