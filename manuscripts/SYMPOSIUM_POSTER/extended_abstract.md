Closed-Loop Reservoir Computing for Learning Robot Arm Movements from a Few Demonstrations

Hiroshi Atsuta¹, Yuji Kawai¹, Minoru Asada¹ ² ³

¹ Symbiotic Intelligent Systems Research Center, Institute for Open and Transdisciplinary Research Initiatives, The University of Osaka, Japan
² International Professional University of Technology in Osaka, Japan
³ Chubu University Academy of Emerging Sciences, Japan

A robot that learns motions from human demonstrations should perform them from postures and under disturbances that no demonstration showed [1]. Learning a motion as a dynamical system meets this need, but established methods each handle one kind of motion: dynamic movement primitives converge to a goal or to a limit cycle [2], and the stable estimator of dynamical systems learns a point attractor [3]. A robot that both reaches and repeats a periodic motion thus needs separate models and a hand-written switch. The proposed reservoir computing framework learns both with one kind of model. An echo state network, a recurrent network with fixed random weights whose linear readout alone is trained [4], [5], is placed in the robot's feedback loop: fed the arm's measured joint angles and a one-hot context, it outputs the joint reference of a proportional–derivative controller. The network, controller, and arm thus form one closed-loop dynamical system.

The framework was tested on a simulated two-link arm, with the network tuned for each task. From hand-taught demonstrations, it learned four tasks: reaching one target from starts across the workspace, reaching one of three targets by context, tracing an ellipse from a single demonstration, and switching between reaching and tracing by context in one network. Because the reference follows the measured posture rather than a schedule, the motions generalized beyond the demonstrations. The arm reached the target or joined the ellipse from 36 untaught starts, missing once in the combined network's reaching, and in all 11,340 runs from rest postures on a grid. After pushes up to four times a base size, it returned to the target or the cycle; when its hand was held, it resumed the ellipse from where it was released. Changing the context, at rest or on the way, sent the arm to the new target in all 108 runs, and the combined network switched between reaching and tracing, a transition no demonstration contains.

Analysis of the closed loop found an attracting fixed point at each taught target and an attracting cycle along the ellipse. A single kind of model, trained by linear regression on a few demonstrations, thus learned discrete and rhythmic movements and the switch between them as attractors of the loop through the robot. A fixed random network with a trained readout has been likened to the cerebellum [6], a link left for future work.

References

[1] B. D. Argall, S. Chernova, M. Veloso, B. Browning, “A survey of robot learning from demonstration” Robotics and Autonomous Systems. 57, 469–483 (2009).
[2] A. J. Ijspeert, J. Nakanishi, H. Hoffmann, P. Pastor, S. Schaal, “Dynamical movement primitives: Learning attractor models for motor behaviors” Neural Computation. 25, 328–373 (2013).
[3] S. M. Khansari-Zadeh, A. Billard, “Learning stable nonlinear dynamical systems with Gaussian mixture models” IEEE Transactions on Robotics. 27, 943–957 (2011).
[4] H. Jaeger, H. Haas, “Harnessing nonlinearity: Predicting chaotic systems and saving energy in wireless communication” Science. 304, 78–80 (2004).
[5] P. Joshi, W. Maass, “Movement generation with circuits of spiking neurons” Neural Computation. 17, 1715–1738 (2005).
[6] T. Yamazaki, S. Tanaka, “The cerebellum as a liquid state machine” Neural Networks. 20, 290–297 (2007).
