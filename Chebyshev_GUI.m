function Chebyshev_GUI
% GUI for the Chebyshev Transformer AI model (N = 7)
% Run your original script first so that Chebyshev_Dataset.xlsx exists.
    am = 0.05;
    if ~exist('Chebyshev_Dataset.xlsx', 'file')
        errordlg('Chebyshev_Dataset.xlsx not found. Run your original script first.');
        return;
    end
    T  = readtable('Chebyshev_Dataset.xlsx');
    Z0 = T.Z0(1);
    x  = max(abs((T.ZL_Real + 1j*T.ZL_Imag - Z0)./(T.ZL_Real + 1j*T.ZL_Imag + Z0)), am);
    Y  = [T.Z1, T.Z2, T.Z3, T.Z4, T.Z5, T.Z6, T.Z7];
    % Keep complete N = 7 rows only (a mixed-N dataset has empty cells)
    ok = all(isfinite(Y), 2);
    assert(any(ok), 'No N = 7 rows in Chebyshev_Dataset.xlsx');
    x = x(ok);  Y = Y(ok,:);
    isTrain = mod((1:numel(x))', 5) ~= 0;
    ui.am = am;  ui.Z0 = Z0;
    ui.xmin = min(x(isTrain));  ui.xmax = max(x(isTrain));
    ui.net = train_net(x(isTrain), log(Y(isTrain,:)/Z0), 6, ui.xmin, ui.xmax);

    fig = uifigure('Name', 'Chebyshev Transformer - AI Model', 'Position', [100 60 1000 580]);
    g = uigridlayout(fig, [6 3]);
    g.ColumnWidth = {130, 230, '1x'};
    g.RowHeight   = {25, 25, 35, 40, '1x', 90};

    a = uilabel(g, 'Text', 'Load R (Ohm)');      a.Layout.Row = 1;  a.Layout.Column = 1;
    b = uilabel(g, 'Text', 'Load X (Ohm)');      b.Layout.Row = 2;  b.Layout.Column = 1;
    ui.R = uieditfield(g, 'numeric', 'Value', 100);  ui.R.Layout.Row = 1;  ui.R.Layout.Column = 2;
    ui.X = uieditfield(g, 'numeric', 'Value', 50);   ui.X.Layout.Row = 2;  ui.X.Layout.Column = 2;
    btn = uibutton(g, 'Text', 'Predict');        btn.Layout.Row = 3;  btn.Layout.Column = [1 2];
    ui.msg = uilabel(g, 'Text', '', 'WordWrap', 'on');
    ui.msg.Layout.Row = 4;  ui.msg.Layout.Column = [1 2];
    ui.tbl = uitable(g, 'ColumnName', {'Section', 'Equations', 'AI model', 'Error %'});
    ui.tbl.Layout.Row = 5;  ui.tbl.Layout.Column = [1 2];
    ui.ax = uiaxes(g);
    ui.ax.Layout.Row = [1 5];  ui.ax.Layout.Column = 3;

    p = uigridlayout(g, [2 7]);
    p.Layout.Row = 6;  p.Layout.Column = [1 3];
    p.RowHeight = {20, 40};  p.Padding = [0 0 0 0];
    ui.Zbox = cell(1, 7);
    for n = 1:7
        h = uilabel(p, 'Text', sprintf('Z%d (Ohm)', n), 'HorizontalAlignment', 'center');
        h.Layout.Row = 1;  h.Layout.Column = n;
        ui.Zbox{n} = uilabel(p, 'Text', '-', 'FontSize', 20, 'FontWeight', 'bold', ...
                             'HorizontalAlignment', 'center', 'BackgroundColor', [0.85 0.92 1]);
        ui.Zbox{n}.Layout.Row = 2;  ui.Zbox{n}.Layout.Column = n;
    end

    btn.ButtonPushedFcn = @(src, event) predict_callback(ui);
    predict_callback(ui);
end

function predict_callback(ui)
    ZL = ui.R.Value + 1j*ui.X.Value;
    if ui.R.Value <= 0
        ui.msg.Text = 'R must be positive.';
        return;
    end
    xu = max(abs((ZL - ui.Z0)/(ZL + ui.Z0)), ui.am);
    Zm = design_eq(ZL, ui.Z0, ui.am);
    Za = predict_Z(ui.net, ZL, ui.Z0, ui.am);
    ui.tbl.Data = [(1:7)', Zm', Za', (100*abs(Za - Zm)./Zm)'];
    for n = 1:7
        ui.Zbox{n}.Text = sprintf('%.3f', Za(n));    % AI model values
    end
    if xu < ui.xmin || xu > ui.xmax
        ui.msg.Text = sprintf('Z0 = %g Ohm. WARNING: load outside training range.', ui.Z0);
    else
        ui.msg.Text = sprintf('Z0 = %g Ohm, |Gamma| = %.4f', ui.Z0, xu);
    end
    theta = linspace(0, pi, 1000);
    ZLn = ui.Z0*exp(2*xu);
    plot(ui.ax, 2*theta/pi, response([Zm ZLn], ui.Z0, theta), 'b', ...
                2*theta/pi, response([Za ZLn], ui.Z0, theta), 'r--', ...
                [0 2], [ui.am ui.am], 'k:', 'LineWidth', 1.5);
    ylim(ui.ax, [0 0.3]);  grid(ui.ax, 'on');
    xlabel(ui.ax, 'f / f0');  ylabel(ui.ax, '|Gamma|');
    title(ui.ax, 'Frequency response (N = 7)');
    legend(ui.ax, 'Equations', 'AI model', 'Ripple limit');
end

function g = response(Z, Z0, theta)
    G = 0.5*diff(log([Z0, Z]));
    g = abs(exp(-2j*theta(:)*(0:numel(G)-1))*G(:)).';
end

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
