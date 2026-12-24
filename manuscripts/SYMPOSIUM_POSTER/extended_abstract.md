Attractors Through the Body: Learning Robot Arm Movements from a Few Demonstrations with an Echo State Network in the Loop

Hiroshi Atsuta¹, Yuji Kawai¹, Minoru Asada¹ ² ³

¹ Symbiotic Intelligent Systems Research Center, Institute for Open and Transdisciplinary Research Initiatives, The University of Osaka, Japan
² International Professional University of Technology in Osaka, Japan
³ Chubu University Academy of Emerging Sciences, Japan

A robot that learns a motion from demonstrations must perform it from postures and under disturbances that no demonstration showed [1]. Learning the motion as a dynamical system meets this need, but each established method is built for one kind of motion: dynamic movement primitives (DMPs) converge to a goal or to a limit cycle [2], and the stable estimator of dynamical systems (SEDS) learns a point attractor [3]. A robot that must both reach and repeat a periodic motion thus needs a model for each task and a hand-written switch between them.

This study asks whether one kind of model can learn both from a few demonstrations, using reservoir computing [4], [5], which has also generated movements [6]. An echo state network (ESN) has fixed random recurrent weights; only its linear readout is trained, by ridge regression. Here the ESN sits in the robot's feedback loop: it is fed the arm's measured joint angles and a one-hot context and outputs the joint reference of a proportional–derivative controller, so reservoir, controller, and arm form one dynamical system, whose attractors are called here closed-loop neural attractors learned from demonstration. Unlike those of attractor networks [7], they are not stored in the weights and exist only with the loop through the arm closed.

The framework was tested on a simulated two-link planar arm, with an ESN of 800 leaky tanh neurons updated every 10 ms and tuned per task. Four tasks were learned from hand-taught demonstrations: R, reaching one target from starts across the workspace (nine demonstrations); T, reaching one of three targets named by the context (27); E, tracing an ellipse repeatedly (one demonstration); and S, reaching or tracing the ellipse in one network as the context selects.

Because the reference follows the measured posture rather than a schedule, the arm did each task from 36 unseen starts: R and T held at the target from all, E joined the ellipse from all, and S held from 35 and cycled from all. After pushes up to four times a base size, every run of R and E returned to the target or the cycle, as did E's after its hand was held. All 108 changes of T's context led to the new target, and S switched between reaching and tracing, a transition no demonstration contains.

Analyzing the reservoir and arm dynamics as one system explains these behaviors. Each taught target is an attracting fixed point, found by Newton's method as in [8]. E's ellipse is an attracting cycle whose largest Lyapunov exponent is near zero, so its phase is neutral: a disturbed motion keeps its place on the cycle, not its timing. From each of 1,620 rest postures, for seven pairs of network and context (11,340 runs), the arm reached the attractor of its task. Moving the context between taught values switched between the attractors without blending them.

Against DMPs and SEDS given the same demonstrations and controller, the ESN succeeded in about as many runs on every task except S's reach (43 of 45 runs, against 45 for SEDS), with one kind of model for all four tasks. Trained on a single demonstration, five ESNs held at R's target in 176 of 180 runs from unseen starts, against 26 and 7 of 36 for a DMP and SEDS, a trend on one task. The costs are large initial torques from far starts and attractors found by selecting reservoirs, not guaranteed by training. Such a network also resembles a reservoir model of the cerebellum [9], a link to the brain left untested here.

References

[1] B. D. Argall, S. Chernova, M. Veloso, and B. Browning, "A survey of robot learning from demonstration," Robotics and Autonomous Systems, vol. 57, no. 5, pp. 469–483, 2009.
[2] A. J. Ijspeert, J. Nakanishi, H. Hoffmann, P. Pastor, and S. Schaal, "Dynamical movement primitives: Learning attractor models for motor behaviors," Neural Computation, vol. 25, no. 2, pp. 328–373, 2013.
[3] S. M. Khansari-Zadeh and A. Billard, "Learning stable nonlinear dynamical systems with Gaussian mixture models," IEEE Transactions on Robotics, vol. 27, no. 5, pp. 943–957, 2011.
[4] H. Jaeger and H. Haas, "Harnessing nonlinearity: Predicting chaotic systems and saving energy in wireless communication," Science, vol. 304, no. 5667, pp. 78–80, 2004.
[5] M. Lukoševičius and H. Jaeger, "Reservoir computing approaches to recurrent neural network training," Computer Science Review, vol. 3, no. 3, pp. 127–149, 2009.
[6] P. Joshi and W. Maass, "Movement generation with circuits of spiking neurons," Neural Computation, vol. 17, no. 8, pp. 1715–1738, 2005.
[7] M. Khona and I. R. Fiete, "Attractor and integrator networks in the brain," Nature Reviews Neuroscience, vol. 23, no. 12, pp. 744–766, 2022.
[8] D. Sussillo and O. Barak, "Opening the black box: Low-dimensional dynamics in high-dimensional recurrent neural networks," Neural Computation, vol. 25, no. 3, pp. 626–649, 2013.
[9] T. Yamazaki and S. Tanaka, "The cerebellum as a liquid state machine," Neural Networks, vol. 20, no. 3, pp. 290–297, 2007.
