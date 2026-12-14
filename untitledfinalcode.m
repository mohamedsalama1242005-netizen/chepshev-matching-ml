%% SECTION 1: Parameters & Dataset Generation
clear; clc; close all;

% --- Design Constants ---
N_design = 7;       % The main design is for 7 sections (for the dataset)
am = 0.05;          % Maximum ripple factor
NumSamples = 250;   % Total size of the dataset

% --- User Input for Z0 ---
Z0_const = input('Enter the characteristic impedance Z0 (Ohms): ');
while isempty(Z0_const) || ~isscalar(Z0_const) || ~isreal(Z0_const) || Z0_const <= 0
    disp('Invalid input. Z0 must be a positive real number.');
    Z0_const = input('Enter the characteristic impedance Z0 (Ohms): ');
end

% --- Generate ZL (Load Impedance) Ranges ---
% Real Part: 280 down to 30 (Integers, Descending)
RL_values = round(linspace(280, 30, NumSamples))'; 
RL_values = sort(RL_values, 'descend'); 

% Imaginary Part: 190 down to -60 (Integers, Descending)
XL_values = round(linspace(190, -60, NumSamples))';
XL_values = sort(XL_values, 'descend');

% Combine into Complex ZL
ZL_complex = RL_values + 1j * XL_values;

% String Representation for Excel (e.g., "280+190i")
ZL_String = compose("%d%+di", RL_values, XL_values);

%% SECTION 2: Chebyshev Transformer Calculation (N=7 Only for Dataset)
% Pre-allocate arrays
Z1 = zeros(NumSamples, 1);
Z2 = zeros(NumSamples, 1);
Z3 = zeros(NumSamples, 1);
Z4 = zeros(NumSamples, 1);
Z5 = zeros(NumSamples, 1);
Z6 = zeros(NumSamples, 1);
Z7 = zeros(NumSamples, 1);
ZL_New = zeros(NumSamples, 1);   % Load seen after Z7

for i = 1:NumSamples
    ZL = ZL_complex(i);
    
    % 1. Magnitude of mismatch
    Gamma_L_mag = abs((ZL - Z0_const) / (ZL + Z0_const));
    
    % 2. Chebyshev Constant S (for N=7)
    val_check = (1/N_design) * acosh((1/am) * Gamma_L_mag);
    
    % Check for real/valid S calculation (if mismatch < ripple, S=1)
    if ((1/am) * Gamma_L_mag) < 1
        S = 1; 
    else
        S = cosh(val_check);
    end
    
    % 3. Reflection Coefficients (Gamma_n) for N = 7
    Gamma0 = (am/2) * S^7;
    Gamma1 = (am/2) * (7*S^7 - 7*S^5);
    Gamma2 = (am/2) * (21*S^7 - 35*S^5 + 14*S^3);
    Gamma3 = (am/2) * (35*S^7 - 70*S^5 + 42*S^3 - 7*S);
    
    % Symmetry for N=7
    Gamma4 = Gamma3;
    Gamma5 = Gamma2;
    Gamma6 = Gamma1;
    Gamma7 = Gamma0;
    
    % 4. Section Impedances (Zn)
    Z1(i) = Z0_const * exp(2 * Gamma0);
    Z2(i) = Z1(i) * exp(2 * Gamma1);
    Z3(i) = Z2(i) * exp(2 * Gamma2);
    Z4(i) = Z3(i) * exp(2 * Gamma3);
    Z5(i) = Z4(i) * exp(2 * Gamma4);
    Z6(i) = Z5(i) * exp(2 * Gamma5);
    Z7(i) = Z6(i) * exp(2 * Gamma6);
    
    % 5. New ZL (the load that this transformer actually matches)
    ZL_New(i) = Z7(i) * exp(2 * Gamma7);
end

% Difference between the new ZL and the original load magnitude
Error_Ohm = ZL_New - abs(ZL_complex);

%% SECTION 3: Create and Export Dataset
Z0_col = repmat(Z0_const, NumSamples, 1);

% Create Table with ALL columns
Dataset = table(Z0_col, ZL_String, RL_values, XL_values, Z1, Z2, Z3, Z4, Z5, Z6, Z7, ZL_New, Error_Ohm, ...
    'VariableNames', {'Z0', 'ZL_Complex', 'ZL_Real', 'ZL_Imag', 'Z1', 'Z2', 'Z3', 'Z4', 'Z5', 'Z6', 'Z7', 'ZL_New', 'Error'});

filename = 'Chebyshev_Dataset.xlsx';
writetable(Dataset, filename);
fprintf('Dataset successfully created and saved as %s\n', filename);
disp('First 5 rows of the dataset:');
disp(head(Dataset, 5));

%% SECTION 4: Plotting Comparison (N = 1, 2, 3, 4, 5, 6, 7)
% We plot the response for Sample #1 to compare bandwidths.

sample_idx = 1; 
ZL_plot = ZL_complex(sample_idx);
Gamma_L_mag_plot = abs((ZL_plot - Z0_const) / (ZL_plot + Z0_const));

% Frequency Vector
theta = linspace(0, pi, 1000); 
f_norm = 2 * theta / pi;

figure('Color', 'w', 'Position', [100, 100, 1000, 600]);
hold on;
colors = parula(7);   % Smooth, clean color gradient
legends = {};

% Loop through N=1 to N=7
for n_val = 1:7
    
    % 1. Calculate S for this specific N
    val_check = (1/am) * Gamma_L_mag_plot;
    if val_check < 1
        S_n = 1;
    else
        S_n = cosh( (1/n_val) * acosh(val_check) );
    end
    
    % 2. Calculate Chebyshev Polynomial T_n(x)
    x = S_n * cos(theta);
    
    switch n_val
        case 1
            Tn = x;
        case 2
            Tn = 2*x.^2 - 1;
        case 3
            Tn = 4*x.^3 - 3*x;
        case 4
            Tn = 8*x.^4 - 8*x.^2 + 1;
        case 5
            Tn = 16*x.^5 - 20*x.^3 + 5*x;
        case 6
            Tn = 32*x.^6 - 48*x.^4 + 18*x.^2 - 1;
        case 7
            Tn = 64*x.^7 - 112*x.^5 + 56*x.^3 - 7*x;
    end
    
    % 3. Calculate Gamma Magnitude
    Gamma_mag_n = am * abs(Tn);
    
    % 4. Plot (N=7 thicker)
    if n_val == 7
        plot(f_norm, Gamma_mag_n, 'LineWidth', 3, 'Color', colors(n_val,:));
    else
        plot(f_norm, Gamma_mag_n, 'LineWidth', 1.2, 'Color', colors(n_val,:));
    end
    
    legends{end+1} = ['N = ' num2str(n_val)];
end

% Formatting
yline(am, '--r', 'LineWidth', 1.2);
title('Chebyshev Response vs Number of Sections (N)');
subtitle(['Z_L = ' num2str(real(ZL_plot)) ' + j' num2str(imag(ZL_plot)) ' \Omega']);
xlabel('Normalized Frequency (f/f0)');
ylabel('Reflection Coefficient |\Gamma|');
legend([legends, 'Ripple Limit (0.05)'], 'Location', 'eastoutside');
grid on; grid minor;

% Zoom on the important region
ylim([0, 0.15]);
xlim([0, 2]);
set(gca, 'FontSize', 12, 'MinorGridAlpha', 0.1);
hold off;

% Save high-quality image (hide axes toolbar first)
ax = gca;
ax.Toolbar.Visible = 'off';
exportgraphics(gcf, 'Chebyshev_Response.png', 'Resolution', 300);