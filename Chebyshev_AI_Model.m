%% AI Model for the Chebyshev Transformer (N = 7)
% Run your original script first (it creates Chebyshev_Dataset.xlsx), then run this file.
% No toolboxes needed.
clear; clc;
am = 0.05;  N = 7;  H = 6;

%% 1) Read the dataset
T  = readtable('Chebyshev_Dataset.xlsx');
Z0 = T.Z0(1);
ZL = T.ZL_Real + 1j*T.ZL_Imag;
Y  = [T.Z1, T.Z2, T.Z3, T.Z4, T.Z5, T.Z6, T.Z7];
% Keep complete N = 7 rows only (a mixed-N dataset has empty cells)
ok = all(isfinite(Y), 2);
assert(any(ok), 'No N = 7 rows in Chebyshev_Dataset.xlsx');
x  = max(abs((ZL - Z0)./(ZL + Z0)), am);      % model input

ZL = ZL(ok);  x = x(ok);  Y = Y(ok,:);

%% 2) Train (80%) and test (20%)
isTest = mod((1:numel(x))', 5) == 0;
xmin = min(x(~isTest));  xmax = max(x(~isTest));
net  = train_net(x(~isTest), log(Y(~isTest,:)/Z0), H, xmin, xmax);
E = Z0*exp(run_net(net, x(isTest))) - Y(isTest,:);
fprintf('Test MAE = %.5f Ohm, Max error = %.5f Ohm\n', mean(abs(E(:))), max(abs(E(:))));

%% 3) Verification with new loads (not in the dataset)
ZL_new = [100+50i, 150-30i, 60+80i, 220+120i, 90+40i];
for i = 1:numel(ZL_new)
    assert(~any(ZL == ZL_new(i)), 'This load is already in the dataset');
    Zm = design_eq(ZL_new(i), Z0, am);
    Za = predict_Z(net, ZL_new(i), Z0, am);
    fprintf('\nZL = %g%+gi Ohm\n  n |  Equations |   AI model |  Error %%\n', ...
            real(ZL_new(i)), imag(ZL_new(i)));
    fprintf('  %d | %10.4f | %10.4f | %8.4f\n', [1:N; Zm; Za; 100*abs(Za-Zm)./Zm]);
end

%% 4) Predict any new load
ZLu = input('\nEnter a new ZL (e.g. 120+40i): ');
xu  = max(abs((ZLu - Z0)/(ZLu + Z0)), am);
if xu < xmin || xu > xmax
    warning('This load is outside the training range, prediction may be inaccurate.');
end
disp('Predicted Z1..Z7 (Ohm):');
disp(predict_Z(net, ZLu, Z0, am));

%% ---------------- Local functions ----------------
function Z = design_eq(ZL, Z0, am)
    % Same equations as the original script (N = 7)
    S = cosh(acosh(max(abs((ZL - Z0)/(ZL + Z0))/am, 1))/7);
    G0 = (am/2)*S^7;
    G1 = (am/2)*(7*S^7 - 7*S^5);
    G2 = (am/2)*(21*S^7 - 35*S^5 + 14*S^3);
    G3 = (am/2)*(35*S^7 - 70*S^5 + 42*S^3 - 7*S);
    Z = Z0*exp(2*cumsum([G0 G1 G2 G3 G3 G2 G1]));
end

function net = train_net(x, Y, H, xmin, xmax)
    % 1-input, H tanh neurons, linear outputs, Levenberg-Marquardt training
    net.xmin = xmin;  net.xmax = xmax;
    u = 2*(x - xmin)/(xmax - xmin) - 1;
    [M, K] = size(Y);
    w = 2*ones(1,H);  b = -w.*linspace(-1,1,H);
    V = zeros(H+1, K);
    p = [w'; b'; V(:)];
    mu = 1e-2;
    [e, J] = net_error(p, u, Y, H);
    for it = 1:500
        dp = -(J'*J + mu*eye(numel(p))) \ (J'*e);
        [enew, Jnew] = net_error(p + dp, u, Y, H);
        if sum(enew.^2) < sum(e.^2)
            p = p + dp;  e = enew;  J = Jnew;  mu = max(mu/5, 1e-9);
        else
            mu = mu*5;
        end
        if mu > 1e8 || sqrt(mean(e.^2)) < 1e-7, break; end
    end
    net.w = p(1:H)';  net.b = p(H+1:2*H)';
    net.V = reshape(p(2*H+1:end), H+1, K);
end

function [e, J] = net_error(p, u, Y, H)
    [M, K] = size(Y);
    w = p(1:H)';  b = p(H+1:2*H)';
    V = reshape(p(2*H+1:end), H+1, K);
    A = tanh(u*w + repmat(b, M, 1));
    Phi = [A, ones(M,1)];
    e = reshape(Phi*V - Y, [], 1);
    J = zeros(M*K, numel(p));
    for k = 1:K
        r = (k-1)*M + (1:M);
        dA = (1 - A.^2).*repmat(V(1:H,k)', M, 1);
        J(r, 1:H)     = dA.*repmat(u, 1, H);
        J(r, H+1:2*H) = dA;
        J(r, 2*H + (k-1)*(H+1) + (1:H+1)) = Phi;
    end
end

function Y = run_net(net, x)
    u = 2*(x - net.xmin)/(net.xmax - net.xmin) - 1;
    A = tanh(u*net.w + repmat(net.b, numel(u), 1));
    Y = [A, ones(numel(u),1)]*net.V;
end

function Z = predict_Z(net, ZL, Z0, am)
    x = max(abs((ZL - Z0)/(ZL + Z0)), am);
    Z = Z0*exp(run_net(net, x));
end
