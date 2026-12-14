%% 7-SECTION CHEBYSHEV MATCHING TRANSFORMER
% Complex Load -> Transmission Line -> 7 Quarter-Wave Sections
% Exact frequency response using ABCD matrices
% Numerical optimization of section impedances

clc;
clear;
close all;

%% PART 1: INPUT PARAMETERS

Z0 = 50;
Zc = 50;
ZL_original = 100 + 1j*50;

N = 7;
am = 0.05;

fprintf('========== PROJECT INPUTS ==========\n');
fprintf('Z0 = %.2f Ohm\n',Z0);
fprintf('Original Load = %.2f + j%.2f Ohm\n',...
    real(ZL_original),imag(ZL_original));
fprintf('Number of sections = %d\n',N);
fprintf('Ripple factor = %.4f\n',am);

%% PART 2: CANCEL IMAGINARY LOAD USING TRANSMISSION LINE

R = real(ZL_original);
X = imag(ZL_original);

p = [Zc*X, R^2 + X^2 - Zc^2, -Zc*X];

roots_t = roots(p);
valid_roots = real(roots_t(abs(imag(roots_t)) < 1e-10));
valid_roots = valid_roots(valid_roots > 0);

if isempty(valid_roots)
    error('No positive transmission line solution.');
end

t = min(valid_roots);

beta_l = atan(t);
line_length = beta_l/(2*pi);

ZL = Zc*(ZL_original + 1j*Zc*t)/...
    (Zc + 1j*ZL_original*t);

fprintf('\n========== TRANSMISSION LINE ==========\n');
fprintf('tan(beta*l) = %.8f\n',t);
fprintf('Line length = %.8f lambda\n',line_length);
fprintf('Transformed load = %.8f + j%.8f Ohm\n',...
    real(ZL),imag(ZL));

%% PART 3: INITIAL REFLECTION COEFFICIENT

rho = (ZL-Z0)/(ZL+Z0);

fprintf('\n========== REFLECTION ==========\n');
fprintf('Initial reflection coefficient = %.8f\n',rho);

%% PART 4: CHEBYSHEV PARAMETERS

argument = abs(rho)/am;

if argument <= 1
    error('Design condition requires |rho| > am.');
end

sec_theta_m = cosh(acosh(argument)/N);
theta_m = acos(1/sec_theta_m);

fprintf('\nTheta_m = %.8f rad\n',theta_m);
fprintf('Theta_m = %.6f degrees\n',rad2deg(theta_m));

%% PART 5: GENERATE IDEAL CHEBYSHEV RESPONSE

theta = linspace(0,pi,1001);

x = sec_theta_m*cos(theta);

T0 = ones(size(x));
T1 = x;

for k = 2:N
    T2 = 2*x.*T1-T0;
    T0 = T1;
    T1 = T2;
end

TN = T1;

% Constant A from the Chebyshev edge condition

x_edge = sec_theta_m;

T0_edge = 1;
T1_edge = x_edge;

for k = 2:N
    T2_edge = 2*x_edge*T1_edge-T0_edge;
    T0_edge = T1_edge;
    T1_edge = T2_edge;
end

Aconst = rho/T1_edge;

Gamma_ideal = abs(Aconst*TN);

%% PART 6: PASSBAND DEFINITION

passband = theta >= theta_m & ...
           theta <= pi-theta_m;

theta_pass = theta(passband);
Gamma_target = Gamma_ideal(passband);

%% PART 7: INITIAL SECTION IMPEDANCES

% Geometric progression used as the initial guess

Z_initial = Z0*(real(ZL)/Z0).^((1:N)/(N+1));

initial_parameters = log(Z_initial);

%% PART 8: CONSTRAINED OPTIMIZATION USING FMINCON

% Use the previous impedance values as initial guess

Z_start = [55.79803902 62.20521096 ...
    71.27224722 82.42128212 96.08997392 ...
    109.19987896 120.11960581];

% Optimization variables:
% x(1:7) = logarithms of section impedances
% x(8)   = maximum allowed reflection

x0 = [log(Z_start(:)); 0.05];

% Impedances must increase from section 1 to section 7

Aineq = zeros(6,8);

for k = 1:6
    Aineq(k,k) = 1;
    Aineq(k,k+1) = -1;
end

bineq = zeros(6,1);

% Bounds

lb = [log(50)*ones(7,1); 0];
ub = [log(200)*ones(7,1); 0.05];

% Objective: minimize maximum reflection

objective = @(x) x(8);

% Nonlinear constraints

nonlcon = @(x) transformerConstraints(...
    x,theta_pass,Z0,ZL);

options = optimoptions('fmincon',...
    'Algorithm','sqp',...
    'Display','iter',...
    'MaxIterations',3000,...
    'MaxFunctionEvaluations',100000,...
    'ConstraintTolerance',1e-9,...
    'OptimalityTolerance',1e-9);

[x_opt,fval,exitflag,output] = fmincon(...
    objective,x0,Aineq,bineq,[],[],...
    lb,ub,nonlcon,options);

Z_sections = exp(x_opt(1:7));

fprintf('\n========== FMINCON RESULTS ==========\n');

fprintf('Exit flag = %d\n',exitflag);

fprintf('Optimized maximum reflection = %.10f\n',x_opt(8));

for k = 1:N
    fprintf('Z%d = %.8f Ohm\n',k,Z_sections(k));
end

if exitflag > 0
    fprintf('Optimization converged successfully.\n');
else
    fprintf('Optimization did not converge successfully.\n');
end

%% PART 9: EXACT FREQUENCY RESPONSE USING ABCD

Gamma_actual = cascadeGamma(Z_sections,theta,Z0,ZL);

Reflection = abs(Gamma_actual);

Reflection_dB = 20*log10(max(Reflection,1e-12));

%% PART 10: PRINT SECTION IMPEDANCES

fprintf('\n========== OPTIMIZED SECTION IMPEDANCES ==========\n');

for k = 1:N
    fprintf('Z%d = %.8f Ohm\n',k,Z_sections(k));
end

%% PART 11: DESIGN VERIFICATION

Gamma_center = cascadeGamma(Z_sections,...
    pi/2,Z0,ZL);

max_passband_reflection = max(Reflection(passband));

rms_error = sqrt(mean(...
    (Reflection(passband)-Gamma_target).^2));

fprintf('\n========== VERIFICATION ==========\n');

fprintf('Reflection at design frequency = %.10f\n',...
    abs(Gamma_center));

fprintf('Maximum passband reflection = %.8f\n',...
    max_passband_reflection);

fprintf('RMS error from ideal Chebyshev response = %.8f\n',...
    rms_error);

fprintf('Target ripple factor = %.8f\n',am);

%% PART 12: FREQUENCY AXIS

f_normalized = 2*theta/pi;

%% PART 13: PLOT ACTUAL AND IDEAL RESPONSE

figure;

subplot(2,1,1);

plot(f_normalized,Reflection,'b','LineWidth',1.8);
hold on;

plot(f_normalized,Gamma_ideal,'r--','LineWidth',1.5);

grid on;

xlabel('Normalized Frequency (f/f0)');
ylabel('|Gamma|');

title('Exact Chebyshev Transformer Response');

legend('Actual ABCD Response','Ideal Chebyshev Response');

subplot(2,1,2);

plot(f_normalized,Reflection_dB,...
    'LineWidth',1.8);

grid on;

xlabel('Normalized Frequency (f/f0)');
ylabel('Reflection (dB)');

title('Actual Reflection Coefficient in dB');

%% PART 14: PLOT SECTION IMPEDANCES

figure;

stem(1:N,Z_sections,'filled','LineWidth',1.5);

grid on;

xlabel('Section Number');
ylabel('Characteristic Impedance (Ohm)');

title('Optimized 7-Section Chebyshev Transformer');

%% PART 15: BANDWIDTH

f_lower = 2*theta_m/pi;
f_upper = 2*(pi-theta_m)/pi;

fprintf('\n========== BANDWIDTH ==========\n');

fprintf('Lower frequency = %.6f f0\n',f_lower);
fprintf('Upper frequency = %.6f f0\n',f_upper);

fprintf('\nDesign calculation finished.\n');

%% LOCAL FUNCTIONS

function J = objectiveCheb(p,theta,Z0,ZL,Gamma_target)

    Z = exp(p);

    Gamma = cascadeGamma(Z,theta,Z0,ZL);

    actual_reflection = abs(Gamma);

    % Minimize maximum actual reflection
    max_reflection = max(actual_reflection);

    % Keep the actual response close to ideal response
    shape_error = mean(...
        (actual_reflection-Gamma_target).^2);

    % Keep impedances increasing
    violations = max(0,Z(1:end-1)-Z(2:end));

    penalty = 10*sum((violations/Z0).^2);

    J = max_reflection + penalty;

end
function Gamma = cascadeGamma(Z,theta,Z0,ZL)

    A = ones(size(theta));
    B = zeros(size(theta));
    C = zeros(size(theta));
    D = ones(size(theta));

    for k = 1:length(Z)

        z = Z(k);

        a = cos(theta);
        b = 1j*z*sin(theta);
        c = 1j*sin(theta)/z;
        d = cos(theta);

        Anew = A.*a+B.*c;
        Bnew = A.*b+B.*d;
        Cnew = C.*a+D.*c;
        Dnew = C.*b+D.*d;

        A = Anew;
        B = Bnew;
        C = Cnew;
        D = Dnew;

    end

    Zin = (A.*ZL+B)./(C.*ZL+D);

    Gamma = (Zin-Z0)./(Zin+Z0);

end
function [c,ceq] = transformerConstraints(x,theta,Z0,ZL)

    Z = exp(x(1:7));
    max_allowed = x(8);

    % Reflection throughout passband

    Gamma = cascadeGamma(Z,theta,Z0,ZL);

    % Maximum reflection must not exceed x(8)

    c = abs(Gamma(:))-max_allowed;

    % Exact matching at design frequency

    Gamma_center = cascadeGamma(Z,pi/2,Z0,ZL);

    ceq = [real(Gamma_center); imag(Gamma_center)];

end