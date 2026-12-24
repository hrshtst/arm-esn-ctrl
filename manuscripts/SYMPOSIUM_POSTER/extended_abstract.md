Learning Discrete and Rhythmic Robot Movements from Demonstration with Closed-Loop Reservoir Neural Attractor

Hiroshi Atsuta¹, Yuji Kawai¹, Minoru Asada¹ ² ³

¹ Symbiotic Intelligent Systems Research Center, Institute for Open and Transdisciplinary Research Initiatives, The University of Osaka, Japan
² International Professional University of Technology in Osaka, Japan
³ Chubu University Academy of Emerging Sciences, Japan

Robots can learn movements from human demonstrations, but must then handle new starting postures and disturbances [1]. A common approach learns each movement as a dynamical system with an attractor: a point attractor for a discrete movement such as reaching, and a limit cycle for a rhythmic one [2]. However, each kind usually needs its own model, and switching between them is programmed by hand. This study asks whether one kind of model can learn both, and the switch between them, from a few demonstrations.

The proposed framework uses an echo state network, a recurrent neural network with fixed random connections whose output layer alone is trained by linear regression [3]. The network is placed in the robot's control loop: at each step, it receives the arm's measured joint angles and a context signal that selects the task, and outputs the next joint target for a feedback controller. The network and the arm thus form one closed-loop system, whose attractors, learned from demonstration, are called here closed-loop neural attractors. Tests used a simulated two-link arm, hand-given demonstrations, and network settings tuned for each task.

The networks learned four tasks: reaching one target, reaching one of three targets chosen by the context, drawing an ellipse from a single demonstration, and switching between reaching and drawing in one network. Because the network reads the arm's actual posture, the arm reached the target or the ellipse in all 11,340 runs from rest postures across the workspace. It also recovered from pushes and a held hand, and followed every change of context. Analysis found a stable fixed point at each target and a stable cycle on the ellipse. One kind of model thus learned discrete and rhythmic movements as attractors of the loop through the robot. Since a random network with a trained output resembles a cerebellum model [4], the approach may also relate to motor learning in the brain.

References

[1] B. D. Argall, S. Chernova, M. Veloso, B. Browning, “A survey of robot learning from demonstration” Robotics and Autonomous Systems. 57, 469–483 (2009).
[2] A. J. Ijspeert, J. Nakanishi, H. Hoffmann, P. Pastor, S. Schaal, “Dynamical movement primitives: Learning attractor models for motor behaviors” Neural Computation. 25, 328–373 (2013).
[3] H. Jaeger, H. Haas, “Harnessing nonlinearity: Predicting chaotic systems and saving energy in wireless communication” Science. 304, 78–80 (2004).
[4] T. Yamazaki, S. Tanaka, “The cerebellum as a liquid state machine” Neural Networks. 20, 290–297 (2007).
