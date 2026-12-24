Learning Discrete and Rhythmic Robot Movements from Demonstration with Closed-Loop Reservoir Neural Attractors

Hiroshi Atsuta¹, Yuji Kawai¹, Minoru Asada¹ ² ³

¹ Symbiotic Intelligent Systems Research Center, Institute for Open and Transdisciplinary Research Initiatives, The University of Osaka, Japan
² International Professional University of Technology in Osaka, Japan
³ Chubu University Academy of Emerging Sciences, Japan

In learning from demonstration, robots must cope with unseen postures and disturbances [1]. Some tasks also combine discrete movements, such as reaching, with rhythmic ones. Model-based methods represent a discrete movement as a point attractor [2], [3] and a rhythmic movement as a limit cycle [2]. Combining them requires separate models and a hand-written switching mechanism. Reservoir computing, in contrast, trains only the linear output layer of a recurrent neural network with fixed random connections. Such networks can reproduce complex dynamics from data [4]. This study asks whether one such network can learn both kinds and the switch from a few demonstrations.

The proposed framework places an echo state network and a joint PD tracker in the robot's control loop. At each step, the network receives the arm's current joint angles and a context signal that selects the task. It outputs the next desired joint angles as the tracker's reference. The network and the arm thus form one closed-loop system. Its attractors, learned from demonstration, are called here closed-loop neural attractors. This study tested the framework on a simulated two-link arm with hand-given demonstrations and per-task network configurations. The four tasks were reaching one target, reaching one of three targets selected by context, drawing an ellipse repeatedly, and switching between reaching and drawing in one network.

A few demonstrations per task, one for the ellipse, sufficed to learn each task. Because the network reads the arm's current state, the arm reached the target or joined the ellipse from postures unseen in training. It returned to its movement after pushes and after its hand was held. It followed every change of context, including switches between reaching and drawing that were never demonstrated. Analysis of the closed loop found a point attractor at each target and a limit cycle along the ellipse. The proposed framework thus learns discrete and rhythmic movements and the switch between them as closed-loop neural attractors.

References

[1] B. D. Argall, S. Chernova, M. Veloso, B. Browning, “A survey of robot learning from demonstration” Robotics and Autonomous Systems. 57, 469–483 (2009).
[2] A. J. Ijspeert, J. Nakanishi, H. Hoffmann, P. Pastor, S. Schaal, “Dynamical movement primitives: Learning attractor models for motor behaviors” Neural Computation. 25, 328–373 (2013).
[3] S. M. Khansari-Zadeh, A. Billard, “Learning stable nonlinear dynamical systems with Gaussian mixture models” IEEE Transactions on Robotics. 27, 943–957 (2011).
[4] H. Jaeger, “The ‘echo state’ approach to analysing and training recurrent neural networks” GMD Report 148, German National Research Center for Information Technology (2001).
