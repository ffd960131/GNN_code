%% run_jinan.m

% Required files:
%   node_jinan.csv
%   edge_jinan.csv
%   traj_jinan.csv


clear; clc; close all;

%% ===================== USER-CONTROLLABLE SETTINGS =====================

nodeFile = "node_jinan.csv";
edgeFile = "edge_jinan.csv";
trajFile = "traj_jinan.csv";

FIG_FONT_NAME = "Times New Roman";
FIG_FONT_SIZE = 18;

SAVE_FIGURES = true;
outputFolder = "jinan_mlp_revised_results";

DT_SECONDS = 300;
DAY_SECONDS = 24 * 3600;
NUM_TIME_BINS = ceil(DAY_SECONDS / DT_SECONDS);

MAX_TRAJ_TO_USE = inf;
READ_SIZE = 50000;

SPEED_MIN_KMH = 3;
SPEED_MAX_KMH = 120;

MIN_DIRECT_TRANSITIONS_FOR_SUPERVISION = 1;

NUM_EPOCHS = 400;

LEARNING_RATE = 0.030;
ADAM_BETA1 = 0.9;
ADAM_BETA2 = 0.999;
ADAM_EPS = 1e-8;

TRAIN_RATIO = 0.70;
VAL_RATIO = 0.15;

LAMBDA_PHYS = 5e-5;
L2_REG = 1e-5;
MINI_BATCH_SIZE = 1024;
HIDDEN_DIM = 32;
DROPOUT_RATE = 0.15;
INPUT_NOISE_STD = 0.01;
INIT_WEIGHT_SCALE = 0.05;
PHYS_BATCH_RATIO = 0.25;


RANDOM_SEED = 42;
rng(RANDOM_SEED);

if SAVE_FIGURES && ~exist(outputFolder, "dir")
    mkdir(outputFolder);
end

fprintf("\n=== Observation-aware graph-informed MLP analysis for Jinan ===\n");

%% ===================== 1. READ NODE AND EDGE FILES =====================

fprintf("Reading node file...\n");

nodeOpts = detectImportOptions(nodeFile, "Delimiter", ",");
nodeOpts.VariableNamingRule = "preserve";
nodeTbl = readtable(nodeFile, nodeOpts);

NodeID = round(nodeTbl.("NodeID"));
nodeLon = nodeTbl.("Longitude");
nodeLat = nodeTbl.("Latitude");
hasCamera = logical(nodeTbl.("HasCamera"));

N = height(nodeTbl);
numCameraNodes = nnz(hasCamera);

maxNodeID = max(NodeID);
nodeIndexByID = zeros(maxNodeID + 1, 1);
nodeIndexByID(NodeID + 1) = (1:N)';

fprintf("Nodes: %d; camera nodes: %d\n", N, numCameraNodes);

fprintf("Reading edge file...\n");

edgeOpts = detectImportOptions(edgeFile, "Delimiter", ",");
edgeOpts.VariableNamingRule = "preserve";
edgeOpts = setvartype(edgeOpts, "Class", "string");
edgeOpts = setvartype(edgeOpts, "Geometry", "string");
edgeTbl = readtable(edgeFile, edgeOpts);

originID = round(edgeTbl.("Origin"));
destID = round(edgeTbl.("Destination"));
edgeClassRaw = lower(strtrim(string(edgeTbl.("Class"))));
edgeClassRaw(edgeClassRaw == "") = "unknown";
edgeGeom = string(edgeTbl.("Geometry"));
edgeLengthM = edgeTbl.("Length");

E = height(edgeTbl);

validOrigin = originID >= 0 & originID <= maxNodeID;
validDest = destID >= 0 & destID <= maxNodeID;

originNodeIdx = zeros(E, 1);
destNodeIdx = zeros(E, 1);

originNodeIdx(validOrigin) = nodeIndexByID(originID(validOrigin) + 1);
destNodeIdx(validDest) = nodeIndexByID(destID(validDest) + 1);

validEdge = originNodeIdx > 0 & destNodeIdx > 0;

fprintf("Edges: %d; valid endpoint edges: %d\n", E, nnz(validEdge));


assert(all(validEdge),'Some edge endpoints are absent from node_jinan.csv.');
pairKey = originID * double(maxNodeID + 1) + destID;
[~,~,pairGroup] = unique(pairKey);
pairMultiplicity = accumarray(pairGroup,1);
uniquePair = pairMultiplicity(pairGroup)==1;
if any(~uniquePair)
    warning('Ambiguous directed endpoint pairs excluded from direct transition lookup: %d edge rows.',nnz(~uniquePair));
end
lookupEdge = validEdge & uniquePair;
pairToEdge = sparse(originID(lookupEdge) + 1, ...
                    destID(lookupEdge) + 1, ...
                    find(lookupEdge), ...
                    maxNodeID + 1, ...
                    maxNodeID + 1);

edgeOriginLon = nodeLon(originNodeIdx);
edgeOriginLat = nodeLat(originNodeIdx);
edgeDestLon = nodeLon(destNodeIdx);
edgeDestLat = nodeLat(destNodeIdx);

edgeMidLon = 0.5 * (edgeOriginLon + edgeDestLon);
edgeMidLat = 0.5 * (edgeOriginLat + edgeDestLat);

edgeOriginCamera = double(hasCamera(originNodeIdx));
edgeDestCamera = double(hasCamera(destNodeIdx));
edgeCameraExposure = 0.5 * (edgeOriginCamera + edgeDestCamera);

[classNames, ~, classID] = unique(edgeClassRaw);
numClasses = numel(classNames);
classOneHot = full(sparse(1:E, classID, 1, E, numClasses));

fprintf("Road classes: %d\n", numClasses);

%% ===================== 2. GEOMETRY FEATURES ============================

fprintf("Computing edge geometry descriptors...\n");

edgeSinuosity = ones(E, 1);
edgeCurvature = zeros(E, 1);
edgeBearing = zeros(E, 1);

for e = 1:E
    [edgeSinuosity(e), edgeCurvature(e), edgeBearing(e)] = ...
        computeGeometryMetrics(edgeGeom(e));
end

edgeSinuosity(~isfinite(edgeSinuosity)) = 1;
edgeCurvature(~isfinite(edgeCurvature)) = 0;
edgeBearing(~isfinite(edgeBearing)) = 0;

%% ===================== 3. GRAPH MATRICES ===============================

fprintf("Constructing graph and line-graph matrices...\n");

IncOrig = sparse(originNodeIdx(validEdge), find(validEdge), 1, N, E);
IncDest = sparse(destNodeIdx(validEdge), find(validEdge), 1, N, E);

A_down = spones(IncDest' * IncOrig);
A_up = A_down';

A_line = spones(A_down + A_up);
A_line = A_line - spdiags(diag(A_line), 0, E, E);
A_line = spones(A_line);

lineDegree = full(sum(A_line, 2));
A_row = spdiags(1 ./ max(lineDegree, 1), 0, E, E) * A_line;

M_cons = IncDest - IncOrig;

nodeInDegree = full(sum(IncDest, 2));
nodeOutDegree = full(sum(IncOrig, 2));
nodeTotalDegree = nodeInDegree + nodeOutDegree;

edgeOriginOutDegree = nodeOutDegree(originNodeIdx);
edgeDestInDegree = nodeInDegree(destNodeIdx);

fprintf("Line-graph nonzeros: %d\n", nnz(A_line));

%% ===================== 4. PROCESS TRAJECTORY FILE ======================

fprintf("Counting trajectory lines...\n");

numTrajInFile = countTextLines(trajFile) - 1;
numTrajToAllocate = min(numTrajInFile, MAX_TRAJ_TO_USE);

if isinf(numTrajToAllocate)
    numTrajToAllocate = numTrajInFile;
end

numTrajToAllocate = double(numTrajToAllocate);

fprintf("Trajectories in file: %d; trajectories to use: %d\n", ...
    numTrajInFile, numTrajToAllocate);

depSec = nan(numTrajToAllocate, 1);
durSec = nan(numTrajToAllocate, 1);
trajLengthM = nan(numTrajToAllocate, 1);
trajAvgSpeedKmh = nan(numTrajToAllocate, 1);
trajNumPoints = nan(numTrajToAllocate, 1);
trajCameraTouchRatio = nan(numTrajToAllocate, 1);

edgeDirectCount = zeros(E, 1);
edgeTravelTimeSum = zeros(E, 1);
edgeTravelTimeCount = zeros(E, 1);
edgeTimeCount = zeros(E, NUM_TIME_BINS);

nodeCameraTimeCount = zeros(N, NUM_TIME_BINS);


sourceStream = RandStream('mt19937ar','Seed',RANDOM_SEED+1000);
sourceEdgeCountA=zeros(E,1); sourceEdgeCountB=zeros(E,1);
sourceCamCountA=zeros(N,1); sourceTrajA=0; sourceTrajB=0;

totalTransitions = 0;
matchedTransitions = 0;
unmatchedTransitions = 0;

ds = tabularTextDatastore(trajFile, "Delimiter", ",", "ReadSize", READ_SIZE);
ds.SelectedVariableNames = ["Points", "DepartureTime", "Duration", "Length"];

processedTraj = 0;
chunkID = 0;

while hasdata(ds)
    chunkID = chunkID + 1;

    if processedTraj >= MAX_TRAJ_TO_USE
        break;
    end

    Tchunk = read(ds);

    remaining = MAX_TRAJ_TO_USE - processedTraj;
    if isinf(remaining)
        takeN = height(Tchunk);
    else
        takeN = min(height(Tchunk), remaining);
    end

    Tchunk = Tchunk(1:takeN, :);

    chunkEdgeIdxCell = cell(takeN, 1);
    chunkEdgeBinCell = cell(takeN, 1);
    chunkEdgeTtCell = cell(takeN, 1);

    chunkCamNodeCell = cell(takeN, 1);
    chunkCamBinCell = cell(takeN, 1);

    for r = 1:takeN
        globalRow = processedTraj + r;

        dep = Tchunk.("DepartureTime")(r);
        dur = Tchunk.("Duration")(r);
        lenM = Tchunk.("Length")(r);

        depSec(globalRow) = dep;
        durSec(globalRow) = dur;
        trajLengthM(globalRow) = lenM;

        if dur > 0
            trajAvgSpeedKmh(globalRow) = (lenM / 1000) / (dur / 3600);
        end

        pointString = Tchunk.("Points")(r);
        [trajNodeIDs, trajTimes] = parseTrajectoryPoints(pointString);

        K = numel(trajNodeIDs);
        trajNumPoints(globalRow) = K;

        if K == 0
            continue;
        end

        knownNodeMask = trajNodeIDs >= 0 & trajNodeIDs <= maxNodeID;
        knownNodeIDs = round(trajNodeIDs(knownNodeMask));
        knownTimes = trajTimes(knownNodeMask);

        knownNodeIdx = nodeIndexByID(knownNodeIDs + 1);
        validKnown = knownNodeIdx > 0 & isfinite(knownTimes);

        knownNodeIdx = knownNodeIdx(validKnown);
        knownTimes = knownTimes(validKnown);

        if ~isempty(knownNodeIdx)
            trajCameraTouchRatio(globalRow) = mean(hasCamera(knownNodeIdx));
        end

        if ~isempty(knownNodeIdx)
            camMaskLocal = hasCamera(knownNodeIdx);
            camNodes = knownNodeIdx(camMaskLocal);
            camTimes = knownTimes(camMaskLocal);

            camBins = floor(camTimes / DT_SECONDS) + 1;
            validCamTime = camBins >= 1 & camBins <= NUM_TIME_BINS;

            chunkCamNodeCell{r} = camNodes(validCamTime);
            chunkCamBinCell{r} = camBins(validCamTime);
        end

        if K >= 2
            o = round(trajNodeIDs(1:end-1));
            d = round(trajNodeIDs(2:end));
            t0 = trajTimes(1:end-1);
            t1 = trajTimes(2:end);

            totalTransitions = totalTransitions + numel(o);

            validPair = o >= 0 & o <= maxNodeID & ...
                        d >= 0 & d <= maxNodeID & ...
                        isfinite(t0) & isfinite(t1);

            oValid = o(validPair);
            dValid = d(validPair);
            t0Valid = t0(validPair);
            t1Valid = t1(validPair);

            if ~isempty(oValid)
                linPair = sub2ind(size(pairToEdge), oValid + 1, dValid + 1);
                eIdx = full(pairToEdge(linPair));

                positiveMatch = eIdx > 0;

                matchedTransitions = matchedTransitions + nnz(positiveMatch);
                unmatchedTransitions = unmatchedTransitions + numel(o) - nnz(positiveMatch);

                if any(positiveMatch)
                    matchedEdges = eIdx(positiveMatch);
                    matchedT0 = t0Valid(positiveMatch);
                    matchedT1 = t1Valid(positiveMatch);
                    transitionTT = matchedT1 - matchedT0;

                    validTT = transitionTT > 0 & isfinite(transitionTT);
                    matchedEdges = matchedEdges(validTT);
                    matchedT0 = matchedT0(validTT);
                    transitionTT = transitionTT(validTT);

                    bins = floor(matchedT0 / DT_SECONDS) + 1;
                    validBins = bins >= 1 & bins <= NUM_TIME_BINS;

                    chunkEdgeIdxCell{r} = matchedEdges(validBins);
                    chunkEdgeBinCell{r} = bins(validBins);
                    chunkEdgeTtCell{r} = transitionTT(validBins);
                end
            else
                unmatchedTransitions = unmatchedTransitions + numel(o);
            end
        end
    end

    chunkEdgeIdx = vertcat(chunkEdgeIdxCell{:});
    chunkEdgeBin = vertcat(chunkEdgeBinCell{:});
    chunkEdgeTt = vertcat(chunkEdgeTtCell{:});

    if ~isempty(chunkEdgeIdx)
        edgeDirectCount = edgeDirectCount + accumarray(chunkEdgeIdx, 1, [E, 1], @sum, 0);
        edgeTravelTimeSum = edgeTravelTimeSum + accumarray(chunkEdgeIdx, chunkEdgeTt, [E, 1], @sum, 0);
        edgeTravelTimeCount = edgeTravelTimeCount + accumarray(chunkEdgeIdx, 1, [E, 1], @sum, 0);
        edgeTimeCount = edgeTimeCount + accumarray([chunkEdgeIdx, chunkEdgeBin], 1, [E, NUM_TIME_BINS], @sum, 0);
    end

    chunkCamNode = vertcat(chunkCamNodeCell{:});
    chunkCamBin = vertcat(chunkCamBinCell{:});

    if ~isempty(chunkCamNode)
        nodeCameraTimeCount = nodeCameraTimeCount + ...
            accumarray([chunkCamNode, chunkCamBin], 1, [N, NUM_TIME_BINS], @sum, 0);
    end


    sourceA = rand(sourceStream,takeN,1)<0.5;
    sourceTrajA=sourceTrajA+nnz(sourceA); sourceTrajB=sourceTrajB+nnz(~sourceA);
    if any(sourceA)
        ea=vertcat(chunkEdgeIdxCell{sourceA}); ca=vertcat(chunkCamNodeCell{sourceA});
        if ~isempty(ea), sourceEdgeCountA=sourceEdgeCountA+accumarray(ea,1,[E,1],@sum,0); end
        if ~isempty(ca), sourceCamCountA=sourceCamCountA+accumarray(ca,1,[N,1],@sum,0); end
    end
    if any(~sourceA)
        eb=vertcat(chunkEdgeIdxCell{~sourceA});
        if ~isempty(eb), sourceEdgeCountB=sourceEdgeCountB+accumarray(eb,1,[E,1],@sum,0); end
    end
    processedTraj = processedTraj + takeN;

    if mod(chunkID, 5) == 0 || processedTraj >= numTrajToAllocate
        fprintf("Processed %d trajectories...\n", processedTraj);
    end
end

depSec = depSec(1:processedTraj);
durSec = durSec(1:processedTraj);
trajLengthM = trajLengthM(1:processedTraj);
trajAvgSpeedKmh = trajAvgSpeedKmh(1:processedTraj);
trajNumPoints = trajNumPoints(1:processedTraj);
trajCameraTouchRatio = trajCameraTouchRatio(1:processedTraj);

fprintf("Trajectory processing complete.\n");
fprintf("Total consecutive transitions: %d\n", totalTransitions);
fprintf("Matched direct edge transitions: %d\n", matchedTransitions);
fprintf("Unmatched transitions: %d\n", unmatchedTransitions);

%% ===================== 5. LINK STATE ESTIMATION ========================

fprintf("Estimating link-level physical states...\n");

qMeanVehPerHour = mean(edgeTimeCount, 2) * (3600 / DT_SECONDS);
qTimeVehPerHour = edgeTimeCount * (3600 / DT_SECONDS);

meanEdgeTT = edgeTravelTimeSum ./ max(edgeTravelTimeCount, 1);

speedObsKmh = nan(E, 1);
validTT = edgeTravelTimeCount > 0 & meanEdgeTT > 0;

speedObsKmh(validTT) = ...
    (edgeLengthM(validTT) / 1000) ./ (meanEdgeTT(validTT) / 3600);

validSpeed = isfinite(speedObsKmh) & ...
             speedObsKmh >= SPEED_MIN_KMH & ...
             speedObsKmh <= SPEED_MAX_KMH;

if any(validSpeed)
    globalMedianSpeed = median(speedObsKmh(validSpeed));
else
    globalMedianSpeed = 35;
end

speedEstKmh = speedObsKmh;

for c = 1:numClasses
    idxCValid = classID == c & validSpeed;
    if any(idxCValid)
        medC = median(speedObsKmh(idxCValid));
    else
        medC = globalMedianSpeed;
    end

    idxCFill = classID == c & ~validSpeed;
    speedEstKmh(idxCFill) = medC;
end

speedEstKmh = min(max(speedEstKmh, SPEED_MIN_KMH), SPEED_MAX_KMH);

densityVehPerKm = qMeanVehPerHour ./ max(speedEstKmh, eps);
travelTimeSec = (edgeLengthM / 1000) ./ max(speedEstKmh, eps) * 3600;

nodeConservationResidual = M_cons * qMeanVehPerHour;
absNodeResidual = abs(nodeConservationResidual);

nodeCameraRateVehPerHour = mean(nodeCameraTimeCount, 2) * (3600 / DT_SECONDS);

%% ===================== 6. CORRECTED TRAIN / VAL / TEST SPLIT ===========

fprintf("Preparing edge-wise training data...\n");

observedEdges = find(edgeDirectCount >= MIN_DIRECT_TRANSITIONS_FOR_SUPERVISION & ...
                     qMeanVehPerHour > 0 & ...
                     isfinite(qMeanVehPerHour));

if numel(observedEdges) < 100
    warning("Few observed edges are available for training. Consider lowering MIN_DIRECT_TRANSITIONS_FOR_SUPERVISION.");
end

[trainEdges, valEdges, testEdges] = stratifiedEdgeSplit( ...
    observedEdges, ...
    qMeanVehPerHour, ...
    edgeCameraExposure, ...
    TRAIN_RATIO, ...
    VAL_RATIO, ...
    RANDOM_SEED);

fprintf("Observed supervised edges: %d\n", numel(observedEdges));
fprintf("Train edges: %d; validation edges: %d; test edges: %d\n", ...
    numel(trainEdges), numel(valEdges), numel(testEdges));

q95 = localPercentile(qMeanVehPerHour(trainEdges), 95);

if ~isfinite(q95) || q95 <= 0
    q95 = max(qMeanVehPerHour(trainEdges));
end

if ~isfinite(q95) || q95 <= 0
    q95 = 1;
end

flowLogScale = log1p(q95);

targetY = log1p(qMeanVehPerHour) / flowLogScale;
targetY(~isfinite(targetY)) = 0;

qScalePhys = q95 + 1;

%% ===================== 7. LEAKAGE-FREE GRAPH FEATURES ==================

fprintf("Constructing training-masked graph features...\n");

qKnownTrain = zeros(E, 1);
qKnownTrain(trainEdges) = qMeanVehPerHour(trainEdges);

qKnownTrainNorm = log1p(qKnownTrain) / flowLogScale;

qNeighborDown = A_down;
degDown = full(sum(qNeighborDown, 2));
A_down_row = spdiags(1 ./ max(degDown, 1), 0, E, E) * qNeighborDown;

qNeighborUp = A_up;
degUp = full(sum(qNeighborUp, 2));
A_up_row = spdiags(1 ./ max(degUp, 1), 0, E, E) * qNeighborUp;

neighborFlowAll = A_row * qKnownTrainNorm;
neighborFlowDown = A_down_row * qKnownTrainNorm;
neighborFlowUp = A_up_row * qKnownTrainNorm;

neighborObsAll = A_row * double(qKnownTrain > 0);
neighborObsDown = A_down_row * double(qKnownTrain > 0);
neighborObsUp = A_up_row * double(qKnownTrain > 0);

originCamRate = nodeCameraRateVehPerHour(originNodeIdx) / max(qScalePhys, 1);
destCamRate = nodeCameraRateVehPerHour(destNodeIdx) / max(qScalePhys, 1);

edgeLengthLog = log1p(edgeLengthM);
edgeLengthLog(~isfinite(edgeLengthLog)) = 0;

continuousFeatures = [ ...
    edgeLengthLog, ...
    edgeSinuosity, ...
    edgeCurvature, ...
    sin(edgeBearing), ...
    cos(edgeBearing), ...
    edgeCameraExposure, ...
    originCamRate, ...
    destCamRate, ...
    neighborFlowAll, ...
    neighborFlowDown, ...
    neighborFlowUp, ...
    neighborObsAll, ...
    neighborObsDown, ...
    neighborObsUp, ...
    log1p(edgeOriginOutDegree), ...
    log1p(edgeDestInDegree) ...
];

continuousFeatures(~isfinite(continuousFeatures)) = 0;

muFeat = mean(continuousFeatures(trainEdges, :), 1);
sdFeat = std(continuousFeatures(trainEdges, :), 0, 1);
sdFeat(sdFeat < 1e-12) = 1;

continuousFeaturesZ = (continuousFeatures - muFeat) ./ sdFeat;
continuousFeaturesZ(~isfinite(continuousFeaturesZ)) = 0;

X = [ones(E, 1), continuousFeaturesZ, classOneHot];
P = size(X, 2);

contFeatureNames = [ ...
    "log_length", ...
    "sinuosity", ...
    "curvature", ...
    "sin_bearing", ...
    "cos_bearing", ...
    "camera_exposure", ...
    "origin_camera_rate", ...
    "dest_camera_rate", ...
    "neighbor_flow_all", ...
    "neighbor_flow_down", ...
    "neighbor_flow_up", ...
    "neighbor_obs_all", ...
    "neighbor_obs_down", ...
    "neighbor_obs_up", ...
    "origin_out_degree", ...
    "dest_in_degree" ...
];

featureNames = ["Intercept", contFeatureNames, "class:" + classNames(:)'];

%% ===================== 8. TRAIN CORRECTED GRAPH DECODER ================

fprintf("Training graph-informed mini-batch MLP...\n");


trainEdges = trainEdges(:);
valEdges = valEdges(:);
testEdges = testEdges(:);

numTrainEdges = numel(trainEdges);
numMiniBatches = max(1, ceil(numTrainEdges / MINI_BATCH_SIZE));

primaryRngState = rng;
primaryTrainTimer = tic;
% Randomly initialized hidden layer.
W1 = INIT_WEIGHT_SCALE * randn(P, HIDDEN_DIM);
b1 = zeros(1, HIDDEN_DIM);

W2 = INIT_WEIGHT_SCALE * randn(HIDDEN_DIM, 1);
meanTrainTarget = mean(targetY(trainEdges));
b2 = inverseSoftplus(max(meanTrainTarget, 1e-4));

% Adam states.
mW1 = zeros(size(W1));
vW1 = zeros(size(W1));
mb1 = zeros(size(b1));
vb1 = zeros(size(b1));

mW2 = zeros(size(W2));
vW2 = zeros(size(W2));
mb2 = 0;
vb2 = 0;

adamStep = 0;

lossTotalRaw = nan(NUM_EPOCHS, 1);
lossTrainRaw = nan(NUM_EPOCHS, 1);
lossValRaw = nan(NUM_EPOCHS, 1);
lossTestRaw = nan(NUM_EPOCHS, 1);
lossPhysRaw = nan(NUM_EPOCHS, 1);
learningRateRaw = nan(NUM_EPOCHS, 1);
paramNormRaw = nan(NUM_EPOCHS, 1);
gradNormRaw = nan(NUM_EPOCHS, 1);

rmseTrainRaw = nan(NUM_EPOCHS, 1);
rmseValRaw = nan(NUM_EPOCHS, 1);
rmseTestRaw = nan(NUM_EPOCHS, 1);

nodeConsWeight = 1 ./ sqrt(max(nodeTotalDegree, 1));

for epoch = 1:NUM_EPOCHS
    lr = LEARNING_RATE * 0.5 * (1 + cos(pi * (epoch - 1) / NUM_EPOCHS));

    shuffledTrainEdges = trainEdges(randperm(numTrainEdges));

    epochTrainLossSum = 0;
    epochPhysLossSum = 0;
    epochTotalLossSum = 0;
    epochGradNormSum = 0;

    for mb = 1:numMiniBatches
        batchStart = (mb - 1) * MINI_BATCH_SIZE + 1;
        batchEnd = min(mb * MINI_BATCH_SIZE, numTrainEdges);
        batchEdges = shuffledTrainEdges(batchStart:batchEnd);
        batchSize = numel(batchEdges);

        % Mini-batch input with small random perturbation.
        Xb = X(batchEdges, :);
        if INPUT_NOISE_STD > 0
            noiseMask = ones(size(Xb));
            noiseMask(:, 1) = 0; % do not perturb intercept
            Xb = Xb + INPUT_NOISE_STD * randn(size(Xb)) .* noiseMask;
        end

        yb = targetY(batchEdges);

        % -------------------------- Forward pass --------------------------
        Z1 = Xb * W1 + b1;
        H1 = reluStable(Z1);

        if DROPOUT_RATE > 0
            dropoutMask = double(rand(size(H1)) > DROPOUT_RATE) / max(1 - DROPOUT_RATE, eps);
            H1Drop = H1 .* dropoutMask;
        else
            dropoutMask = ones(size(H1));
            H1Drop = H1;
        end

        zBatch = H1Drop * W2 + b2;
        yHatBatch = softplusStable(zBatch);
        dy_dzBatch = sigmoidStable(zBatch);

        batchResidual = yHatBatch - yb;
        trainLossBatch = mean(batchResidual .^ 2);

        % ----------------------- Physics regularization -------------------

        [yHatAllTrainMode, cacheAllTrainMode] = decoderForward( ...
            X, W1, b1, W2, b2, 0, false);

        expoArg = min(yHatAllTrainMode * flowLogScale, 30);
        qHatVehPerHour = expm1(expoArg);
        dq_dy = flowLogScale * exp(expoArg);

        consResidual = nodeConsWeight .* ((M_cons * qHatVehPerHour) / qScalePhys);
        physLoss = mean(consResidual .^ 2);

        totalLossBatch = trainLossBatch + ...
                         LAMBDA_PHYS * physLoss + ...
                         L2_REG * (sum(W1(:) .^ 2) + sum(W2(:) .^ 2) + sum(b1(:) .^ 2) + b2 .^ 2);

        % ------------------------- Backpropagation ------------------------
        gradYBatch = zeros(batchSize, 1);
        gradYBatch(:) = (2 / batchSize) * batchResidual;

        gradZBatch = gradYBatch .* dy_dzBatch;

        gradW2 = H1Drop' * gradZBatch;
        gradb2 = sum(gradZBatch);

        gradH1Drop = gradZBatch * W2';
        gradH1 = gradH1Drop .* dropoutMask;
        gradZ1 = gradH1 .* double(Z1 > 0);

        gradW1 = Xb' * gradZ1;
        gradb1 = sum(gradZ1, 1);

        % Physics gradient through full-graph decoder.
        gradPhysQ = (2 / N) * ...
            (M_cons' * (nodeConsWeight .^ 2 .* ((M_cons * qHatVehPerHour) / qScalePhys))) ...
            / qScalePhys;

        gradPhysY = gradPhysQ .* dq_dy;
        gradPhysZ = gradPhysY .* cacheAllTrainMode.dy_dz;

        gradPhysW2 = cacheAllTrainMode.H1' * gradPhysZ;
        gradPhysb2 = sum(gradPhysZ);

        gradPhysH1 = gradPhysZ * W2';
        gradPhysZ1 = gradPhysH1 .* double(cacheAllTrainMode.Z1 > 0);

        gradPhysW1 = X' * gradPhysZ1;
        gradPhysb1 = sum(gradPhysZ1, 1);

        gradW1 = gradW1 + LAMBDA_PHYS * gradPhysW1 + 2 * L2_REG * W1;
        gradb1 = gradb1 + LAMBDA_PHYS * gradPhysb1 + 2 * L2_REG * b1;
        gradW2 = gradW2 + LAMBDA_PHYS * gradPhysW2 + 2 * L2_REG * W2;
        gradb2 = gradb2 + LAMBDA_PHYS * gradPhysb2 + 2 * L2_REG * b2;

        gradNorm = sqrt( ...
            sum(gradW1(:) .^ 2) + ...
            sum(gradb1(:) .^ 2) + ...
            sum(gradW2(:) .^ 2) + ...
            gradb2 .^ 2);

        % --------------------------- Adam update --------------------------
        adamStep = adamStep + 1;

        [W1, mW1, vW1] = adamUpdate(W1, gradW1, mW1, vW1, adamStep, lr, ADAM_BETA1, ADAM_BETA2, ADAM_EPS);
        [b1, mb1, vb1] = adamUpdate(b1, gradb1, mb1, vb1, adamStep, lr, ADAM_BETA1, ADAM_BETA2, ADAM_EPS);
        [W2, mW2, vW2] = adamUpdate(W2, gradW2, mW2, vW2, adamStep, lr, ADAM_BETA1, ADAM_BETA2, ADAM_EPS);
        [b2, mb2, vb2] = adamUpdate(b2, gradb2, mb2, vb2, adamStep, lr, ADAM_BETA1, ADAM_BETA2, ADAM_EPS);

        epochTrainLossSum = epochTrainLossSum + trainLossBatch * batchSize;
        epochPhysLossSum = epochPhysLossSum + physLoss;
        epochTotalLossSum = epochTotalLossSum + totalLossBatch;
        epochGradNormSum = epochGradNormSum + gradNorm;
    end

    % -------------------------- Epoch evaluation --------------------------
    [yHatAll, ~] = decoderForward(X, W1, b1, W2, b2, 0, false);

    trainResidual = yHatAll(trainEdges) - targetY(trainEdges);
    valResidual = yHatAll(valEdges) - targetY(valEdges);
    testResidualY = yHatAll(testEdges) - targetY(testEdges);

    trainLoss = mean(trainResidual .^ 2);
    valLoss = mean(valResidual .^ 2);
    testLoss = mean(testResidualY .^ 2);

    expoArgEval = min(yHatAll * flowLogScale, 30);
    qHatVehPerHourEval = expm1(expoArgEval);

    consResidualEval = nodeConsWeight .* ((M_cons * qHatVehPerHourEval) / qScalePhys);
    physLossEval = mean(consResidualEval .^ 2);

    totalLossEval = trainLoss + ...
                    LAMBDA_PHYS * physLossEval + ...
                    L2_REG * (sum(W1(:) .^ 2) + sum(W2(:) .^ 2) + sum(b1(:) .^ 2) + b2 .^ 2);

    lossTotalRaw(epoch) = totalLossEval;
    lossTrainRaw(epoch) = trainLoss;
    lossValRaw(epoch) = valLoss;
    lossTestRaw(epoch) = testLoss;
    lossPhysRaw(epoch) = physLossEval;
    learningRateRaw(epoch) = lr;
    paramNormRaw(epoch) = sqrt(sum(W1(:) .^ 2) + sum(W2(:) .^ 2) + sum(b1(:) .^ 2) + b2 .^ 2);
    gradNormRaw(epoch) = epochGradNormSum / numMiniBatches;

    rmseTrainRaw(epoch) = sqrt(mean((qHatVehPerHourEval(trainEdges) - qMeanVehPerHour(trainEdges)) .^ 2));
    rmseValRaw(epoch) = sqrt(mean((qHatVehPerHourEval(valEdges) - qMeanVehPerHour(valEdges)) .^ 2));
    rmseTestRaw(epoch) = sqrt(mean((qHatVehPerHourEval(testEdges) - qMeanVehPerHour(testEdges)) .^ 2));
end

primaryTrainingSeconds = toc(primaryTrainTimer);
primaryInferenceTimer = tic;
[yPred, ~] = decoderForward(X, W1, b1, W2, b2, 0, false);
qPredVehPerHour = expm1(min(yPred * flowLogScale, 30));
primaryInferenceSeconds = toc(primaryInferenceTimer);

trainRMSE = sqrt(mean((qPredVehPerHour(trainEdges) - qMeanVehPerHour(trainEdges)) .^ 2));
valRMSE = sqrt(mean((qPredVehPerHour(valEdges) - qMeanVehPerHour(valEdges)) .^ 2));
testRMSE = sqrt(mean((qPredVehPerHour(testEdges) - qMeanVehPerHour(testEdges)) .^ 2));

trainMAE = mean(abs(qPredVehPerHour(trainEdges) - qMeanVehPerHour(trainEdges)));
valMAE = mean(abs(qPredVehPerHour(valEdges) - qMeanVehPerHour(valEdges)));
testMAE = mean(abs(qPredVehPerHour(testEdges) - qMeanVehPerHour(testEdges)));

fprintf("Training complete.\n");
fprintf("Final raw train loss: %.6g\n", lossTrainRaw(end));
fprintf("Final raw validation loss: %.6g\n", lossValRaw(end));
fprintf("Final raw test loss: %.6g\n", lossTestRaw(end));
fprintf("Train RMSE: %.4f veh/h; validation RMSE: %.4f veh/h; test RMSE: %.4f veh/h\n", ...
    trainRMSE, valRMSE, testRMSE);
fprintf("Train MAE: %.4f veh/h; validation MAE: %.4f veh/h; test MAE: %.4f veh/h\n", ...
    trainMAE, valMAE, testMAE);
%% ===================== 9. DERIVED DIAGNOSTICS ==========================

fprintf("Computing observability and diagnostic scores...\n");

cameraNodeIdx = find(hasCamera);

nearestCameraDistNodeKm = nearestPointDistanceKmBlock( ...
    nodeLon, nodeLat, nodeLon(cameraNodeIdx), nodeLat(cameraNodeIdx), 1000);

nearestCameraDistEdgeKm = nearestPointDistanceKmBlock( ...
    edgeMidLon, edgeMidLat, nodeLon(cameraNodeIdx), nodeLat(cameraNodeIdx), 1000);

edgeInformationScore = log1p(qPredVehPerHour) .* ...
                       (1 + edgeCameraExposure) ./ ...
                       (1 + nearestCameraDistEdgeKm);

edgeInformationScore = normalize01(edgeInformationScore);

nodeIncidentPredFlow = full((abs(M_cons) > 0) * qPredVehPerHour);

nodeCandidateCameraValue = normalize01(nodeIncidentPredFlow) .* ...
                          (1 - double(hasCamera)) .* ...
                          (1 + normalize01(absNodeResidual)) .* ...
                          (1 + normalize01(nearestCameraDistNodeKm));

nodeCameraVulnerability = normalize01(nodeIncidentPredFlow + nodeCameraRateVehPerHour) .* ...
                          double(hasCamera);

nodeCandidateCameraValue = normalize01(nodeCandidateCameraValue); % Eq. (98)
nodeCandidateCameraValue(~isfinite(nodeCandidateCameraValue)) = 0;
nodeCameraVulnerability(~isfinite(nodeCameraVulnerability)) = 0;

neighborPredFlow = A_row * qPredVehPerHour;
localFlowDisagreement = abs(qPredVehPerHour - neighborPredFlow);
localFlowDisagreement(lineDegree == 0) = 0;

predictionResidualAll = qPredVehPerHour - qMeanVehPerHour;
absPredictionResidualAll = abs(predictionResidualAll);

timeAxisHours = ((1:NUM_TIME_BINS) - 0.5) * DT_SECONDS / 3600;

depValid = isfinite(depSec) & depSec >= 0 & depSec < DAY_SECONDS;
depBins = floor(depSec(depValid) / DT_SECONDS) + 1;
depCounts = accumarray(depBins, 1, [NUM_TIME_BINS, 1], @sum, 0);
depCumulative = cumsum(depCounts) / max(sum(depCounts), 1);

meanSpeedByTime = fixedBinMean(depSec, trajAvgSpeedKmh, NUM_TIME_BINS, 0, DAY_SECONDS);
meanTouchByTime = fixedBinMean(depSec, trajCameraTouchRatio, NUM_TIME_BINS, 0, DAY_SECONDS);
meanLengthByTime = fixedBinMean(depSec, trajLengthM / 1000, NUM_TIME_BINS, 0, DAY_SECONDS);
meanPointsByTime = fixedBinMean(depSec, trajNumPoints, NUM_TIME_BINS, 0, DAY_SECONDS);

directTransitionsByBin = sum(edgeTimeCount, 1)';
cameraObsByBin = sum(nodeCameraTimeCount, 1)';
cameraCumulative = cumsum(cameraObsByBin) / max(sum(cameraObsByBin), 1);

activeEdgesByTime = sum(edgeTimeCount > 0, 1)';
activeEdgeShareByTime = activeEdgesByTime / E;
networkFlowByTime = sum(qTimeVehPerHour, 1)';
meanActiveFlowByTime = networkFlowByTime ./ max(activeEdgesByTime, 1);

flowHHIByTime = zeros(NUM_TIME_BINS, 1);
for k = 1:NUM_TIME_BINS
    qk = qTimeVehPerHour(:, k);
    sk = sum(qk);
    if sk > 0
        pk = qk / sk;
        flowHHIByTime(k) = sum(pk .^ 2);
    else
        flowHHIByTime(k) = NaN;
    end
end

nodeInPredFlow = full(IncDest * qPredVehPerHour);
nodeOutPredFlow = full(IncOrig * qPredVehPerHour);
nodeThroughputPred = nodeInPredFlow + nodeOutPredFlow;

maxLagBins = 24;
[autoLag, flowAutocorr] = localAutocorr(networkFlowByTime, maxLagBins);
[~, activeShareAutocorr] = localAutocorr(activeEdgeShareByTime, maxLagBins);
[xcorrLag, cameraEdgeXcorr] = localCrossCorr(directTransitionsByBin, cameraObsByBin, maxLagBins);

featureCorr = localCorrMatrix(continuousFeaturesZ(observedEdges, :));
featureLeverage = sqrt(sum(continuousFeaturesZ .^ 2, 2));

directSupportNorm = normalize01(log1p(edgeDirectCount));
neighborSupportNorm = normalize01(neighborObsAll);
distanceSupportNorm = normalize01(1 ./ (1 + nearestCameraDistEdgeKm));
reconstructionConfidence = normalize01( ...
    0.35 * directSupportNorm + ...
    0.25 * neighborSupportNorm + ...
    0.25 * edgeCameraExposure + ...
    0.15 * distanceSupportNorm);

uncertaintyProxy = normalize01( ...
    0.40 * (1 - reconstructionConfidence) + ...
    0.30 * normalize01(featureLeverage) + ...
    0.30 * normalize01(localFlowDisagreement));

edgePeakFlow = max(qTimeVehPerHour, [], 2);
[~, edgePeakBin] = max(qTimeVehPerHour, [], 2);
edgePeakHour = (edgePeakBin - 0.5) * DT_SECONDS / 3600;
edgePeakHour(edgePeakFlow <= 0) = NaN;

edgeTemporalEntropy = nan(E, 1);
edgeTemporalCV = nan(E, 1);
edgeTemporalBurstiness = nan(E, 1);

for e = 1:E
    qe = qTimeVehPerHour(e, :);
    s = sum(qe);
    m = mean(qe);

    if s > 0
        p = qe / s;
        p = p(p > 0);
        edgeTemporalEntropy(e) = -sum(p .* log(p)) / log(NUM_TIME_BINS);
    end

    if m > 0
        edgeTemporalCV(e) = std(qe, 0, 2) / m;
        edgeTemporalBurstiness(e) = (std(qe, 0, 2) - m) / (std(qe, 0, 2) + m + eps);
    end
end

temporalMeanResidual = nan(NUM_TIME_BINS, 1);
temporalMAEResidual = nan(NUM_TIME_BINS, 1);

for k = 1:NUM_TIME_BINS
    idx = qTimeVehPerHour(:, k) > 0;
    if any(idx)
        rk = qTimeVehPerHour(idx, k) - qPredVehPerHour(idx);
        temporalMeanResidual(k) = mean(rk, "omitnan");
        temporalMAEResidual(k) = mean(abs(rk), "omitnan");
    end
end

valEdges = valEdges(:);
valObsFlow = qMeanVehPerHour(valEdges);
valPredFlow = qPredVehPerHour(valEdges);
valSignedResidual = valPredFlow - valObsFlow;
valAbsResidualOnly = abs(valSignedResidual);
valRelativeAbsResidual = valAbsResidualOnly ./ (valObsFlow + 1);
valLogResidual = log1p(valPredFlow) - log1p(valObsFlow);
valTargetY = targetY(valEdges);
valLength = edgeLengthM(valEdges);
valCameraExposure = edgeCameraExposure(valEdges);
valNearestCameraDist = nearestCameraDistEdgeKm(valEdges);
valLineDegree = lineDegree(valEdges);
valBearing = edgeBearing(valEdges);
valClassID = classID(valEdges);
valConfidence = reconstructionConfidence(valEdges);
valUncertainty = uncertaintyProxy(valEdges);
valFeatureLeverage = featureLeverage(valEdges);
valNeighborObs = neighborObsAll(valEdges);
valDirectSupport = log1p(edgeDirectCount(valEdges));


valMaskAll = zeros(E, 1);
valMaskAll(valEdges) = 1;

valSignedResidualAll = zeros(E, 1);
valSignedResidualAll(valEdges) = valSignedResidual;

valAbsResidualAllOnly = zeros(E, 1);
valAbsResidualAllOnly(valEdges) = valAbsResidualOnly;

valNeighborCount = A_line * valMaskAll;
valNeighborSignedResidual = (A_line * valSignedResidualAll) ./ max(valNeighborCount, 1);
valNeighborAbsResidual = (A_line * valAbsResidualAllOnly) ./ max(valNeighborCount, 1);

valNeighborSignedResidual(valNeighborCount == 0) = NaN;
valNeighborAbsResidual(valNeighborCount == 0) = NaN;

valNeighborSignedResidualOnly = valNeighborSignedResidual(valEdges);
valNeighborAbsResidualOnly = valNeighborAbsResidual(valEdges);

valStdResidual = (valSignedResidual - mean(valSignedResidual, "omitnan")) ./ ...
                 max(std(valSignedResidual, 0, "omitnan"), eps);

valMeanAgreement = 0.5 * (valPredFlow + valObsFlow);

%% ===================== FIGURE 1 ========================================

fig1 = figure(1); clf(fig1); set(fig1, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

nexttile;
scatter(nodeLon, nodeLat, 4, [0.70 0.70 0.70], "filled"); hold on;
scatter(nodeLon(hasCamera), nodeLat(hasCamera), 10, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(a) Road nodes and camera nodes");
axis equal tight; grid on;

xticks(116.8:0.1:117.3);


nexttile;
scatter(edgeMidLon, edgeMidLat, 8, edgeLengthM, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(b) Edge length distribution in space");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 1000]); cb.Ticks = (0:200:1000);
xticks(116.8:0.1:117.3);

nexttile;
[classCount, classLabels] = groupStringCounts(edgeClassRaw);
[topClassCount, idxTopClass] = topK(classCount, min(12, numel(classCount)));
bar(topClassCount);
set(gca, "XTickLabel", classLabels(idxTopClass), "XTickLabelRotation", 45);
ylabel("Number of edges");
% title("(c) Major OSM road classes");

ylim([0 8000]);
yticks(0:2000:8000);

grid on;

nexttile;
[degUnique, degNodeCount, degCameraShare] = degreeCameraStats(nodeTotalDegree, hasCamera);
yyaxis left;
plot(degUnique, degNodeCount, "-o", "LineWidth", 1.2, "MarkerSize", 3);
ylabel("Number of nodes");

ylim([0 4000]);
yticks(0:1000:4000);

yyaxis right;
plot(degUnique, degCameraShare, "-s", "LineWidth", 1.2, "MarkerSize", 3);

ylim([0 1]);
yticks(0:0.2:1);

ylabel("Camera-node share");
xlabel("Total directed degree");
% title("(d) Degree distribution and camera share");
grid on;

xlim([0 20]);
xticks(0:4:20);

nexttile;
sampleE = min(E, 1200);
spy(A_line(1:sampleE, 1:sampleE));
% title("(e) Sampled line-graph sparsity");
xlabel("Edge index"); ylabel("Edge index");
xlim([0, 1200]);
xticks(0:400:1200);
ylim([0, 1200]);
yticks(0:400:1200);

nexttile;
camExpByClass = zeros(numClasses, 1);
for c = 1:numClasses
    camExpByClass(c) = mean(edgeCameraExposure(classID == c));
end
[topCamExp, idxCamClass] = topK(camExpByClass, min(12, numel(camExpByClass)));
bar(topCamExp);
set(gca, "XTickLabel", classNames(idxCamClass), "XTickLabelRotation", 45);
ylabel("Mean endpoint camera exp.");
% title("(f) Camera exposure by road class");
grid on;

ylim([0 0.5]);
yticks(0:0.1:0.5);


applyFigureStyle(fig1, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig1, outputFolder, "Figure_1_network_sensing", SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);

%% ===================== FIGURE 2 ========================================

fig2 = figure(2); clf(fig2); set(fig2, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

validTrip = isfinite(durSec) & durSec > 0 & ...
            isfinite(trajLengthM) & trajLengthM > 0 & ...
            isfinite(trajAvgSpeedKmh) & trajAvgSpeedKmh > 0 & trajAvgSpeedKmh < 150;

tripSample = sampleIndex(find(validTrip), 12000);

nexttile;
yyaxis left;
plot(timeAxisHours, depCumulative, "LineWidth", 1.6);
ylabel("Cum. departure share");

ylim([0 1]);
yticks(0:0.2:1);


yyaxis right;
plot(timeAxisHours, cameraCumulative, "LineWidth", 1.4);
ylabel("Cum. camera-obs. share");
ylim([0 1]);
yticks(0:0.2:1);
xlabel("Time of day (h)");
% title("(a) Cumulative departure and camera evidence");
xlim([0 24]); grid on;
xticks([0,5,10,15,20,24]);


nexttile;
scatter(durSec(tripSample) / 60, trajLengthM(tripSample) / 1000, ...
        8, trajAvgSpeedKmh(tripSample), "filled");
xlabel("Trip duration (min)");
ylabel("Trip length (km)");
% title("(b) Duration-length-speed manifold");
grid on; 
cb=colorbar;
 clim([0 100]); cb.Ticks = (0:20:100);
xlim([0 400]); 
xticks(0:100:400);
ylim([0 300]); 
yticks(0:50:300);

nexttile;
scatter(trajLengthM(tripSample) / 1000, trajNumPoints(tripSample), ...
        8, durSec(tripSample) / 60, "filled");
xlabel("Trip length (km)");
ylabel("Number of trajectory points");
% title("(c) Trajectory sampling-resolution manifold");
grid on; 
cb=colorbar;
clim([0 300]); cb.Ticks = (0:50:300);
xlim([0 300]); 
xticks(0:50:300);
ylim([0 1000]); 
yticks(0:200:1000);


nexttile;
yyaxis left;
plot(timeAxisHours, meanSpeedByTime, "LineWidth", 1.5);
ylabel("Mean trip speed (km·h^{-1})");
ylim([20 40]);
yticks(20:5:40);

yyaxis right;
plot(timeAxisHours, meanLengthByTime, "LineWidth", 1.5);

ylim([0 12]);
yticks(0:2:12);

ylabel("Mean trip length (km)");
xlabel("Time of day (h)");
% title("(d) Time-varying speed and trip length");
xlim([0 24]); grid on;
xticks([0,5,10,15,20,24]);


nexttile;
plot(timeAxisHours, meanTouchByTime, "LineWidth", 1.5); hold on;
plot(timeAxisHours, meanPointsByTime ./ max(meanPointsByTime, [], "omitnan"), "LineWidth", 1.5);
xlabel("Time of day (h)");
ylabel("Norma. traj. observability");
legend(["Camera-touch ratio", "Normalized point count"], "Location", "best");
% title("(e) Temporal observability signatures");
ylim([0 1]);
yticks(0:0.2:1);
xlim([0 24]); grid on;
xticks([0,5,10,15,20,24]);

nexttile;
scatter(trajCameraTouchRatio(tripSample), trajAvgSpeedKmh(tripSample), ...
        8, trajLengthM(tripSample) / 1000, "filled");
xlabel("Trajectory camera-touch ratio");
ylabel("Average speed (km·h^{-1})");
% title("(f) Observability-speed-length relation");
grid on; 

xlim([0 1]);
xticks(0:0.2:1);

cb=colorbar;
clim([0 10]); cb.Ticks = (0:2:10);


applyFigureStyle(fig2, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig2, outputFolder, "Figure_2_continuous_trajectory_diagnostics", SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);

%% ===================== FIGURE 3 ========================================

fig3 = figure(3); clf(fig3); set(fig3, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');


nexttile;

validSupportMap = isfinite(edgeLengthM) & isfinite(edgeSinuosity) & isfinite(edgeDirectCount) & ...
                  edgeLengthM > 0 & edgeSinuosity > 0;

if any(validSupportMap)
    xLenMap = log1p(edgeLengthM(validSupportMap));
    ySinMap = edgeSinuosity(validSupportMap);
    zSupportMap = log1p(edgeDirectCount(validSupportMap));

    [xLenGrid, ySinGrid, zMeanSupportGrid] = twoDimensionalBinnedMeanGrid( ...
        xLenMap, ySinMap, zSupportMap, 18, 18);

    imagesc(xLenGrid, ySinGrid, zMeanSupportGrid);
    set(gca, "YDir", "normal");
    xlabel("log(1 + edge length)");
    ylabel("Edge sinuosity");
    % title("(a) Geometry-conditioned direct-transition evidence");
    cb=colorbar;
    xlim([1, 9]);
    xticks(1:9);
ylim([1, 15]);
yticks([1,2,4,6,8,10,12,14,15]);
 clim([0 8]); cb.Ticks = (0:2:8);

    grid on;
else
    text(0.5, 0.5, "No valid edge-geometry support data", ...
         "HorizontalAlignment", "center");
    axis off;
    title("(a) Geometry-conditioned direct-transition evidence");
end

nexttile;
[~, topEdgeIdx] = topK(edgeDirectCount, min(60, E));
imagesc(qTimeVehPerHour(topEdgeIdx, :));
xlabel("Time bin"); ylabel("Top-flow edge rank");
% title("(b) Edge-time flow tensor, top edges");
cb=colorbar;
    xlim([1, 280]);
    xticks([1,50,100,150,200,250,280]);
ylim([1, 60]);
yticks([1,10,20,30,40,50,60]);
 clim([0 2500]); cb.Ticks = (0:500:2500);


nexttile;
scatter(nodeLon, nodeLat, 5, [0.75 0.75 0.75], "filled"); hold on;
scatter(nodeLon(hasCamera), nodeLat(hasCamera), 12, log1p(nodeCameraRateVehPerHour(hasCamera)), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(c) Camera node observation intensity");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 8]); cb.Ticks = (0:2:8);
xticks(116.8:0.1:117.3);

nexttile;
cameraRates = nodeCameraRateVehPerHour;
[~, topCamIdxLocal] = topK(cameraRates(cameraNodeIdx), min(60, numCameraNodes));
topCamNodes = cameraNodeIdx(topCamIdxLocal);
imagesc(nodeCameraTimeCount(topCamNodes, :) * (3600 / DT_SECONDS));
xlabel("Time bin"); ylabel("Top camera-node rank");
% title("(d) Camera-time count tensor");
cb=colorbar;
    xlim([1, 280]);
    xticks([1,50,100,150,200,250,280]);
ylim([1, 60]);
yticks([1,10,20,30,40,50,60]);
 clim([0 3000]); cb.Ticks = (0:500:3000);

nexttile;
validSupportTT = edgeDirectCount > 0 & meanEdgeTT > 0 & isfinite(meanEdgeTT);
supportSample = sampleIndex(find(validSupportTT), 10000);
scatter(log1p(edgeDirectCount(supportSample)), meanEdgeTT(supportSample), ...
        8, speedEstKmh(supportSample), "filled");
xlabel("log(1 + direct transition count)");
ylabel("Mean direct transition time (s)");
% title("(e) Support-time-speed evidence geometry");
grid on; 
cb=colorbar;
clim([0 80]); cb.Ticks = (0:20:80);

nexttile;
scatter(directTransitionsByBin, cameraObsByBin, 24, timeAxisHours, "filled");
xlabel("Direct edge transitions per bin");
ylabel("Camera observations per bin");
% title("(f) Camera-edge temporal coupling");
grid on;
cb=colorbar;
clim([0 25]); cb.Ticks = (0:5:25);


applyFigureStyle(fig3, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig3, outputFolder, "Figure_3_link_flow_evidence", SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);

%% ===================== FIGURE 4 ========================================

fig4 = figure(4); clf(fig4); set(fig4, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

nexttile;
scatter(edgeMidLon, edgeMidLat, 8, log1p(qMeanVehPerHour), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(a) Observed mean edge flow");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 6]); cb.Ticks = (0:1:6);
xticks(116.8:0.1:117.3);


nexttile;
scatter(edgeMidLon, edgeMidLat, 8, speedEstKmh, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(b) Estimated link speed");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 100]); cb.Ticks = (0:20:100);
xticks(116.8:0.1:117.3);


nexttile;
scatter(edgeMidLon, edgeMidLat, 8, densityVehPerKm, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(c) Estimated link density");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 20]); cb.Ticks = (0:4:20);
xticks(116.8:0.1:117.3);



nexttile;
scatter(edgeMidLon, edgeMidLat, 8, travelTimeSec, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(d) Estimated link travel time");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 200]); cb.Ticks = (0:40:200);
xticks(116.8:0.1:117.3);



nexttile;
scatter(nodeLon, nodeLat, 8, log1p(absNodeResidual), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(e) Node conservation residual");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 5]); cb.Ticks = (0:1:5);
xticks(116.8:0.1:117.3);



nexttile;
validFD = densityVehPerKm > 0 & speedEstKmh > 0 & ...
          isfinite(densityVehPerKm) & isfinite(speedEstKmh);
scatter(densityVehPerKm(validFD), speedEstKmh(validFD), 8, log1p(qMeanVehPerHour(validFD)), "filled");
xlabel("Density (veh km^{-1})"); ylabel("Speed (km·h^{-1})");
% title("(f) Empirical fundamental-diagram view");
grid on; 
cb=colorbar;
 clim([0 6]); cb.Ticks = (0:1:6);


applyFigureStyle(fig4, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig4, outputFolder, "Figure_4_physical_states", SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);

%% ===================== FIGURE 5 ========================================

fig5 = figure(5); clf(fig5); set(fig5, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

nexttile;
rawRMSE = [rmseTrainRaw, rmseValRaw, rmseTestRaw];
rmseSmoothWindow = 15;
rmseMovingMean = movmean(rawRMSE, rmseSmoothWindow, 1, 'Endpoints', 'shrink');
cc5 = lines(3);
hRaw = gobjects(3,1); hSmooth = gobjects(3,1);
for jj = 1:3
    hRaw(jj) = plot(1:NUM_EPOCHS, rawRMSE(:,jj), '-', ...
        'Color', 0.65 + 0.35*cc5(jj,:), 'LineWidth', 0.9); hold on;
    hSmooth(jj) = plot(1:NUM_EPOCHS, rmseMovingMean(:,jj), '-', ...
        'Color', cc5(jj,:), 'LineWidth', 1.6);
end
xlabel("Epoch");
ylabel("RMSE (veh·h^{-1})");
legend([hRaw; hSmooth], ["Train (raw)", "Validation (raw)", "Test (raw)", ...
    "Train (mean)", "Validation (mean)", "Test (mean)"], "Location", "best");
% title("(a) Raw flow-RMSE trajectory");

xlim([0 400]);
xticks(0:100:400);
ylim([40 100]);
yticks(40:20:100);

grid on;

nexttile;
plot(1:NUM_EPOCHS, lossTrainRaw, "LineWidth", 1.2); hold on;
plot(1:NUM_EPOCHS, lossValRaw, "LineWidth", 1.2);
plot(1:NUM_EPOCHS, lossTestRaw, "LineWidth", 1.2);
xlabel("Epoch"); ylabel("Raw log-flow MSE");
legend(["Train", "Validation", "Test"], "Location", "best");
% title("(b) Raw train / validation / test loss");
grid on;

xlim([0 400]);
xticks(0:100:400);
ylim([0.015 0.035]);
yticks(0.015:0.005:0.035);


nexttile;
plot(1:NUM_EPOCHS, lossValRaw ./ max(lossTrainRaw, eps), "LineWidth", 1.2); hold on;
plot(1:NUM_EPOCHS, lossTestRaw ./ max(lossTrainRaw, eps), "LineWidth", 1.2);
yline(1, "k--", "LineWidth", 0.8);
xlabel("Epoch");
ylabel("Raw loss ratio");
legend(["Validation / train", "Test / train"], "Location", "best");
% title("(c) Raw relative generalization ratio");
grid on;

xlim([0 400]);
xticks(0:100:400);
ylim([1 1.4]);
yticks(1:0.1:1.4);


nexttile;
yyaxis left;
plot(1:NUM_EPOCHS, learningRateRaw, "LineWidth", 1.2);
ylabel("Learning rate");

ylim([0 0.03]);
yticks(0:0.01:0.03);

yyaxis right;
plot(1:NUM_EPOCHS, paramNormRaw, "LineWidth", 1.2);
ylabel("Parameter norm");
xlabel("Epoch");

ylim([2 12]);
yticks(2:2:12);

% title("(d) Optimizer trajectory");
grid on;

xlim([0 400]);
xticks(0:100:400);

nexttile;
plotPredObservedNoLine(qMeanVehPerHour, qPredVehPerHour, trainEdges, valEdges, testEdges);
% title("(e) Predicted versus observed flow");
grid on;

xlim([0 900]);
xticks(0:150:900);
ylim([0 900]);
yticks(0:150:900);

nexttile;
valAbsResidualForFig5 = abs(qPredVehPerHour(valEdges) - qMeanVehPerHour(valEdges));
scatter(edgeMidLon(valEdges), edgeMidLat(valEdges), 12, valAbsResidualForFig5, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(f) Spatial validation residual field");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 100]); cb.Ticks = (0:20:100);
xticks(116.8:0.1:117.3);


applyFigureStyle(fig5, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig5, outputFolder, "Figure_5_corrected_training_diagnostics", SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);

%% ===================== FIGURE 6 ========================================

fig6 = figure(6); clf(fig6); set(fig6, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

classMeanPredFlow = zeros(numClasses, 1);
classMeanSpeed = zeros(numClasses, 1);
classMeanLength = zeros(numClasses, 1);
for c = 1:numClasses
    idxC = classID == c;
    classMeanPredFlow(c) = mean(qPredVehPerHour(idxC), "omitnan");
    classMeanSpeed(c) = mean(speedEstKmh(idxC), "omitnan");
    classMeanLength(c) = mean(edgeLengthM(idxC), "omitnan");
end

[~, idxClassFlow] = topK(classMeanPredFlow, min(12, numClasses));

nexttile;
yyaxis left;
plot(1:numel(idxClassFlow), classMeanPredFlow(idxClassFlow), "-o", "LineWidth", 1.3);
ylabel("Mean pred. flow (veh·h^{-1})");

ylim([0 80]);
yticks(0:20:80);

yyaxis right;
plot(1:numel(idxClassFlow), classMeanSpeed(idxClassFlow), "-s", "LineWidth", 1.3);
ylabel("Mean speed (km·h^{-1})");
set(gca, "XTick", 1:numel(idxClassFlow), ...
         "XTickLabel", classNames(idxClassFlow), ...
         "XTickLabelRotation", 45);
xlabel("Road class rank");
% title("(a) Road-class flow-speed profile");
grid on;
ylim([0 80]);
yticks(0:20:80);

nexttile;
geomSample = sampleIndex((1:E)', 12000);
scatter(edgeSinuosity(geomSample), edgeCurvature(geomSample), ...
        8, log1p(qPredVehPerHour(geomSample)), "filled");
xlabel("Sinuosity");
ylabel("Curvature (rad)");
% title("(b) Geometry-flow manifold");
grid on; 
cb=colorbar; 
xlim([1,16]);
xticks([1,2,4,6,8,10,12,14,16]);
ylim([0,4]);
yticks(0:1:4);
 clim([0 6]); cb.Ticks = (0:1:6);


nexttile;
scatter(lineDegree, qPredVehPerHour, 8, edgeCameraExposure, "filled");
xlabel("Line-graph degree");
ylabel("Predicted flow (veh·h^{-1})");
% title("(c) Topological centrality versus flow");
grid on; colorbar;

ylim([0 1500]);
yticks(0:500:1500);

nexttile;
scatter(edgeMidLon, edgeMidLat, 8, log1p(localFlowDisagreement), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(d) Local graph-flow disagreement");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 6]); cb.Ticks = (0:1:6);
xticks(116.8:0.1:117.3);



nexttile;
nodeSample = sampleIndex((1:N)', 12000);
scatter(nodeInPredFlow(nodeSample), nodeOutPredFlow(nodeSample), ...
        12, nodeCameraRateVehPerHour(nodeSample), "filled");
xlabel("Pred. incoming node flow (veh·h^{-1})");
ylabel("Pred. outgoing node flow (veh·h^{-1})");
% title("(e) Nodal inflow-outflow reconstruction phase");
grid on; 
cb=colorbar;
 clim([0 1400]); cb.Ticks = (0:200:1400);

xlim([0 2500]);
xticks(0:500:2500);


nexttile;
[xDist, yFlowDist] = binnedMeanCurve(nearestCameraDistEdgeKm, qPredVehPerHour, 16);
[~, yDisDist] = binnedMeanCurve(nearestCameraDistEdgeKm, localFlowDisagreement, 16);
yyaxis left;
plot(xDist, yFlowDist, "-o", "LineWidth", 1.3);
ylabel("Mean pred. flow (veh·h^{-1})");

ylim([0 80]);
yticks(0:20:80);

yyaxis right;
plot(xDist, yDisDist, "-s", "LineWidth", 1.3);
ylabel("Mean local disagreement");

ylim([0 25]);
yticks(0:5:25);

xlim([0 2.5]);
xticks(0:0.5:2.5);

xlabel("Distance to nearest camera (km)");
% title("(f) Camera-distance response curve");
grid on;


applyFigureStyle(fig6, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig6, outputFolder, "Figure_6_graph_reconstruction_diagnostics", SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);

%% ===================== FIGURE 7 ========================================

fig7 = figure(7); clf(fig7); set(fig7, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

nexttile;
scatter(edgeMidLon, edgeMidLat, 8, reconstructionConfidence, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(a) Reconstruction confidence field");
axis equal tight; grid on; 
colorbar;
xticks(116.8:0.1:117.3);


nexttile;
confSample = sampleIndex(observedEdges, 12000);
scatter(reconstructionConfidence(confSample), uncertaintyProxy(confSample), ...
        8, edgeInformationScore(confSample), "filled");
xlabel("Reconstruction confidence");
ylabel("Uncertainty proxy");
% title("(b) Confidence-uncertainty-information phase");
grid on; 
cb=colorbar;
 clim([0 1]); cb.Ticks = (0:0.2:1);

xlim([0 1]);
xticks(0:0.2:1);
ylim([0 0.8]);
yticks(0:0.2:0.8);

nexttile;
[xInfoR, yResInfo] = binnedMeanCurve(edgeInformationScore(observedEdges), ...
                                     absPredictionResidualAll(observedEdges), 14);
[~, yUncInfo] = binnedMeanCurve(edgeInformationScore(observedEdges), ...
                                uncertaintyProxy(observedEdges), 14);
yyaxis left;
plot(xInfoR, yResInfo, "-o", "LineWidth", 1.4);
ylabel("Mean abs. residual (veh·h^{-1})");

ylim([0 80]);
yticks(0:20:80);

yyaxis right;
plot(xInfoR, yUncInfo, "-s", "LineWidth", 1.4);

ylim([0 0.5]);
yticks(0:0.1:0.5);

ylabel("Mean uncertainty proxy");
xlabel("Edge information score");

xlim([0 0.8]);
xticks(0:0.2:0.8);
% title("(c) Information-score residual response");
grid on;

nexttile;
scatter(edgeMidLon, edgeMidLat, 8, uncertaintyProxy, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(d) Uncertainty proxy field");
axis equal tight; grid on; colorbar;
xticks(116.8:0.1:117.3);


nexttile;
[sortedUnc, orderUnc] = sort(uncertaintyProxy, "descend");
topUncN = min(500, numel(sortedUnc));
plot(1:topUncN, sortedUnc(1:topUncN), "LineWidth", 1.4); hold on;
plot(1:topUncN, reconstructionConfidence(orderUnc(1:topUncN)), "LineWidth", 1.4);
xlabel("Ranked edge index");
ylabel("Normalized score");
legend(["Uncertainty proxy", "Confidence"], "Location", "best");
% title("(e) Ranked uncertainty-confidence contrast");
grid on;

xlim([0 500]);
xticks(0:100:500);
ylim([0 1]);
yticks(0:0.2:1);

nexttile;
[xConfQ, q25Conf, q50Conf, q75Conf] = binnedQuantileCurve( ...
    reconstructionConfidence(observedEdges), ...
    absPredictionResidualAll(observedEdges), 14);
plot(xConfQ, q50Conf, "-o", "LineWidth", 1.4); hold on;
plot(xConfQ, q25Conf, "--", "LineWidth", 1.0);
plot(xConfQ, q75Conf, "--", "LineWidth", 1.0);
xlabel("Reconstruction confidence");
ylabel("Absolute res. quantile (veh·h^{-1})");
legend(["Median", "25th percentile", "75th percentile"], "Location", "best");
% title("(f) Confidence-conditioned residual envelope");
grid on;

xlim([0.2 1]);
xticks(0.2:0.2:1);
ylim([0 75]);
yticks(0:15:75);


applyFigureStyle(fig7, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig7, outputFolder, "Figure_7_confidence_uncertainty_diagnostics", SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);

%% ===================== FIGURE 8 ========================================

fig8 = figure(8); clf(fig8); set(fig8, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

nexttile;
yyaxis left;
plot(timeAxisHours, activeEdgeShareByTime, "LineWidth", 1.4);

ylim([0 0.5]);
yticks(0:0.1:0.5);

ylabel("Active edge share");
yyaxis right;
plot(timeAxisHours, networkFlowByTime, "LineWidth", 1.4);

ylim([0 2e6]);
yticks(0:0.5e6:2e6);

ylabel("Network flow (veh·h^{-1})");
xlabel("Time of day (h)");
% title("(a) Temporal active-edge and network-flow process");
xlim([0 24]); grid on;
xticks([0,5,10,15,20,24]);


nexttile;
yyaxis left;
plot(timeAxisHours, flowHHIByTime, "LineWidth", 1.4);
ylabel("Flow concentration HHI");

ylim([0 2e-3]);
yticks(0:0.5e-3:2e-3);

yyaxis right;
plot(timeAxisHours, meanActiveFlowByTime, "LineWidth", 1.4);
ylabel("Mean act.-edge flow (veh·h^{-1})");
ylim([0 200]);
yticks(0:50:200);

xlabel("Time of day (h)");
%  title("(b) Temporal flow concentration and active intensity");
xlim([0 24]); grid on;
xticks([0,5,10,15,20,24]);


nexttile;
yyaxis left;
plot(autoLag * DT_SECONDS / 60, flowAutocorr, "-o", "LineWidth", 1.3);
ylabel("Net.-flow autocorrelation");

ylim([0.5 1]);
yticks(0.5:0.1:1);

yyaxis right;
plot(autoLag * DT_SECONDS / 60, activeShareAutocorr, "-s", "LineWidth", 1.3);
ylabel("Act.-edge-share autocorrelation");

ylim([0.6 1]);
yticks(0.6:0.1:1);

xlabel("Lag (min)");
% title("(c) Temporal autocorrelation structure");
grid on;

xlim([0 120]);
xticks(0:20:120);


nexttile;
phaseValid = isfinite(networkFlowByTime(1:end-1)) & isfinite(networkFlowByTime(2:end));
scatter(networkFlowByTime(find(phaseValid)), ...
        networkFlowByTime(find(phaseValid) + 1), ...
        24, activeEdgeShareByTime(find(phaseValid)), "filled");
xlabel("Net. flow at t (veh·h^{-1})");
ylabel("Net. flow at t+1 (veh·h^{-1})");
ylim([0, 2e6]);
yticks(0:0.5e6:2e6);
% title("(d) Network-flow temporal phase portrait");
grid on; 
cb=colorbar;
 clim([0 0.4]); cb.Ticks = (0:0.1:0.4);

xlim([0 16e5]);
xticks(0:4e5:16e5);
ylim([0 2e6]);
yticks(0:0.5e6:2e6);


nexttile;
featureTargetCorr8 = localCorrMatrix([continuousFeaturesZ(trainEdges,:), targetY(trainEdges)]);
featureRankScore8 = abs(featureTargetCorr8(1:end-1,end));
featureRankScore8(~isfinite(featureRankScore8)) = -inf;
[~,featureRank8] = sort(featureRankScore8,'descend');
featureRank8 = featureRank8(1:min(12,numel(featureRank8)));
featureCorr12 = featureCorr(featureRank8,featureRank8);
featureLabels12 = contFeatureNames(featureRank8);
im8 = imagesc(featureCorr12);
set(im8,'AlphaData',isfinite(featureCorr12));
axis square;
cb=colorbar;
set(gca, "XTick", 1:numel(featureLabels12), ...
         "XTickLabel", featureLabels12, ...
         "XTickLabelRotation", 60);
set(gca, "YTick", 1:numel(featureLabels12), ...
         "YTickLabel", featureLabels12);
set(gca, "TickLabelInterpreter", "none");
% title("(e) Correlation matrix of 12 training-ranked continuous features");
clim([0 1]); cb.Ticks = 0:0.2:1;


nexttile;
[xTarTrain, fTarTrain] = empiricalCDF(targetY(trainEdges));
[xTarVal, fTarVal] = empiricalCDF(targetY(valEdges));
[xTarTest, fTarTest] = empiricalCDF(targetY(testEdges));
plot(xTarTrain, fTarTrain, "LineWidth", 1.4); hold on;
plot(xTarVal, fTarVal, "LineWidth", 1.4);
plot(xTarTest, fTarTest, "LineWidth", 1.4);
xlabel("Normalized log-flow target");
ylabel("Empirical CDF");
legend(["Train", "Validation", "Test"], "Location", "best");
% title("(f) Split-wise target-space coverage");
grid on;

xlim([0 1.5]);
xticks(0:0.3:1.5);
ylim([0 1]);
yticks(0:0.2:1);


applyFigureStyle(fig8, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig8, outputFolder, "Figure_8_temporal_feature_diagnostics", SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);

%% ===================== FIGURE 9 ========================================

fig9 = figure(9); clf(fig9); set(fig9, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

candidateNodes = find(~hasCamera);
existingCameraNodes = find(hasCamera);

nexttile;
scatter(nodeLon(candidateNodes), nodeLat(candidateNodes), ...
        10, nodeCandidateCameraValue(candidateNodes), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(a) Candidate camera value field");
axis equal tight; grid on; 
cb=colorbar;
xticks(116.8:0.1:117.3);
 clim([0 0.2]); cb.Ticks = (0:0.04:0.2);

nexttile;
scatter(nodeLon(existingCameraNodes), nodeLat(existingCameraNodes), ...
        12, nodeCameraVulnerability(existingCameraNodes), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(b) Existing-camera vulnerability field");
axis equal tight; grid on; 
cb=colorbar;
xticks(116.8:0.1:117.3);
 clim([0 1]); cb.Ticks = (0:0.2:1);


nexttile;
[rankGain, ~] = topK(nodeCandidateCameraValue(candidateNodes), min(300, numel(candidateNodes)));
[rankVuln, ~] = topK(nodeCameraVulnerability(existingCameraNodes), min(300, numel(existingCameraNodes)));
plot(1:numel(rankGain), rankGain, "LineWidth", 1.4); hold on;
plot(1:numel(rankVuln), rankVuln, "LineWidth", 1.4);
xlabel("Rank");
ylabel("Normalized score");
legend(["Candidate camera value", "Existing-camera vulnerability"], "Location", "best");
% title("(c) Rank-decay of sensing decisions");
grid on;

xlim([0 250]);
xticks(0:50:250);
ylim([0 1]);
yticks(0:0.2:1);

nexttile;
candDecisionSample = sampleIndex(candidateNodes, 12000);
scatter(nodeTotalDegree(candDecisionSample), ...
        nodeCandidateCameraValue(candDecisionSample), ...
        12, nodeThroughputPred(candDecisionSample), "filled");
xlabel("Candidate-node total degree");
ylabel("Candidate camera value");
% title("(d) Candidate degree-value-throughput tradeoff");
grid on; 
cb=colorbar;
 clim([0 2000]); cb.Ticks = (0:400:2000);

xlim([0 18]);
xticks(0:3:18);
ylim([0 1]);
yticks(0:0.2:1);

nexttile;
candSample = sampleIndex(candidateNodes, 12000);
scatter(nearestCameraDistNodeKm(candSample), ...
        nodeThroughputPred(candSample), ...
        12, nodeCandidateCameraValue(candSample), "filled");
xlabel("Distance to nearest camera (km)");
ylabel("Pred. node throughput (veh·h^{-1})");
% title("(e) Candidate gap-throughput-value phase");
grid on; 
cb=colorbar;
 clim([0 0.6]); cb.Ticks = (0:0.1:0.6);

 xlim([0 18]);
xticks(0:3:18);
ylim([0 1]);
yticks(0:0.2:1);


nexttile;
existingRates = nodeCameraRateVehPerHour(existingCameraNodes);
[sortedExistingRate, idxExistingRate] = sort(existingRates, "descend");
sortedExistingNodes = existingCameraNodes(idxExistingRate);
topExistingN = min(300, numel(sortedExistingNodes));
cumObsShare = cumsum(sortedExistingRate(1:topExistingN)) / max(sum(existingRates), eps);
cumThroughputShare = cumsum(nodeThroughputPred(sortedExistingNodes(1:topExistingN))) / ...
                     max(sum(nodeThroughputPred(existingCameraNodes)), eps);
plot(1:topExistingN, cumObsShare, "LineWidth", 1.4); hold on;
plot(1:topExistingN, cumThroughputShare, "LineWidth", 1.4);
xlabel("Top existing cameras ranked by obs. rate");
ylabel("Cumulative share");
legend(["Camera observation share", "Node throughput share"], "Location", "best");
% title("(f) Existing-camera coverage-efficiency curve");
grid on;

 xlim([0 300]);
xticks(0:50:300);
ylim([0 0.5]);
yticks(0:0.1:0.5);


applyFigureStyle(fig9, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig9, outputFolder, "Figure_9_sensing_diagnostics", SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);

%% ===================== FIGURE 10 =======================================

fig10 = figure(10); clf(fig10); set(fig10, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

temporalEdgeSample = sampleIndex(find(edgePeakFlow > 0), 12000);

nexttile;
scatter(edgeMidLon(temporalEdgeSample), edgeMidLat(temporalEdgeSample), ...
        8, edgePeakHour(temporalEdgeSample), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(a) Edge peak-flow hour field");
axis equal tight; grid on; 
cb=colorbar;
xticks(116.8:0.1:117.3);
 clim([0 20]); cb.Ticks = (0:4:20);



nexttile;
scatter(edgeMidLon(temporalEdgeSample), edgeMidLat(temporalEdgeSample), ...
        8, edgeTemporalEntropy(temporalEdgeSample), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(b) Edge temporal-flow entropy field");
axis equal tight; grid on; 
cb=colorbar;
xticks(116.8:0.1:117.3);
 clim([0 1]); cb.Ticks = (0:0.2:1);

nexttile;
scatter(edgePeakHour(temporalEdgeSample), ...
        edgeTemporalBurstiness(temporalEdgeSample), ...
        8, log1p(qMeanVehPerHour(temporalEdgeSample)), "filled");
xlabel("Peak-flow hour");
ylabel("Temporal burstiness");
% title("(c) Peak-time burstiness-flow relation");
grid on; 
cb=colorbar;
 clim([0 6]); cb.Ticks = (0:1:6);
xlim([0, 24]);
xticks([0,5,10,15,20,24]);


nexttile;
validLoop = isfinite(networkFlowByTime) & isfinite(meanSpeedByTime);
scatter(networkFlowByTime(validLoop), meanSpeedByTime(validLoop), ...
        28, timeAxisHours(validLoop), "filled");
xlabel("Network flow (veh·h^{-1})");
ylabel("Mean trip speed (km·h^{-1})");
% title("(d) Diurnal network flow-speed loop");
grid on; 
cb=colorbar;
 clim([0 20]); cb.Ticks = (0:4:20);

 xlim([0 16e5]);
xticks(0:4e5:16e5);
ylim([20 40]);
yticks(20:5:40);


nexttile;
yyaxis left;
plot(timeAxisHours, temporalMeanResidual, "LineWidth", 1.4);
ylabel("Mean temporal res. (veh·h^{-1})");

ylim([-100 150]);
yticks(-100:50:150);

yyaxis right;
plot(timeAxisHours, temporalMAEResidual, "LineWidth", 1.4);
ylabel("Temporal MAE (veh·h^{-1})");

ylim([20 120]);
yticks(20:20:120);


xlabel("Time of day (h)");
% title("(e) Time-resolved reconstruction residual");
xlim([0, 24]);
xticks([0,5,10,15,20,24]);
grid on;


nexttile;
validBurst = isfinite(edgeTemporalCV) & qMeanVehPerHour > 0;
burstSample = sampleIndex(find(validBurst), 12000);
scatter(qMeanVehPerHour(burstSample), edgeTemporalCV(burstSample), ...
        8, edgeCameraExposure(burstSample), "filled");
xlabel("Mean edge flow (veh·h^{-1})");
ylabel("Temporal coeff. of variation");
% title("(f) Mean-flow temporal-variability structure");
grid on; colorbar;


applyFigureStyle(fig10, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig10, outputFolder, "Figure_10_temporal_heterogeneity", SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);

%% ===================== FIGURE 11: VALIDATION DIAGNOSTICS ===============

fig11 = figure(11); clf(fig11); set(fig11, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

nexttile;
[xValPredBin, yValObsBin] = binnedMeanCurve(valPredFlow, valObsFlow, 14);
[~, yValAbsBin] = binnedMeanCurve(valPredFlow, valAbsResidualOnly, 14);
yyaxis left;
plot(xValPredBin, yValObsBin, "-o", "LineWidth", 1.4);
ylabel("Mean observed flow (veh·h^{-1})");

ylim([0 250]);
yticks(0:50:250);

yyaxis right;
plot(xValPredBin, yValAbsBin, "-s", "LineWidth", 1.4);

ylim([0 80]);
yticks(0:20:80);

ylabel("Mean validation absolute residual");
xlabel("Predicted-flow bin center (veh·h^{-1})");
% title("(a) Validation predicted-flow calibration bins");
grid on;

xlim([0 250]);
xticks(0:50:250);

nexttile;
[xValPredQ, q25Val, q50Val, q75Val] = binnedQuantileCurve( ...
    valPredFlow, valSignedResidual, 14);
plot(xValPredQ, q50Val, "-o", "LineWidth", 1.4); hold on;
plot(xValPredQ, q25Val, "--", "LineWidth", 1.0);
plot(xValPredQ, q75Val, "--", "LineWidth", 1.0);
yline(0, "k--", "LineWidth", 0.8);
xlabel("Pred.-flow bin center (veh·h^{-1})");
ylabel("Signed val. res. (veh·h^{-1})");
legend(["Median", "25th percentile", "75th percentile"], "Location", "best");
% title("(b) Validation signed-residual envelope");
grid on;

ylim([-80 40]);
yticks(-80:20:40);
xlim([0 250]);
xticks(0:50:250);


nexttile;
[xLenVal, yRelLenVal] = binnedMeanCurve(valLength, valRelativeAbsResidual, 14);
[~, yAbsLenVal] = binnedMeanCurve(valLength, valAbsResidualOnly, 14);
yyaxis left;
plot(xLenVal, yRelLenVal, "-o", "LineWidth", 1.4);
ylabel("Mean relative abs. error");

ylim([0.4 2]);
yticks(0.4:0.4:2);

yyaxis right;
plot(xLenVal, yAbsLenVal, "-s", "LineWidth", 1.4);
ylabel("Mean abs. error (veh·h^{-1})");

ylim([10 40]);
yticks(10:10:40);

xlabel("Validation edge length (m)");
% title("(c) Length-conditioned validation error");
grid on;

xlim([0 1000]);
xticks(0:200:1000);

nexttile;
[xDistVal, yAbsDistVal] = binnedMeanCurve(valNearestCameraDist, valAbsResidualOnly, 14);
[~, yBiasDistVal] = binnedMeanCurve(valNearestCameraDist, valSignedResidual, 14);
yyaxis left;
plot(xDistVal, yAbsDistVal, "-o", "LineWidth", 1.4);
ylabel("Mean absolute res. (veh·h^{-1})");

ylim([10 40]);
yticks(10:10:40);


yyaxis right;
plot(xDistVal, yBiasDistVal, "-s", "LineWidth", 1.4);
ylabel("Mean signed res. (veh·h^{-1})");
xlabel("Distance to nearest camera (km)");

ylim([-30 10]);
yticks(-30:10:10);

% title("(d) Camera-distance validation bias");
grid on;

xlim([0 1]);
xticks(0:0.2:1);

nexttile;
speedVal = speedEstKmh(valEdges);
[xSpeedGrid, yFlowGrid, zErrGrid] = twoDimensionalBinnedMeanGrid( ...
    speedVal, valObsFlow, valAbsResidualOnly, 18, 18);
imagesc(xSpeedGrid, yFlowGrid, zErrGrid);
set(gca, "YDir", "normal");
xlabel("Estimated speed (km·h^{-1})");
ylabel("Obs. val. flow (veh·h^{-1})");
% title("(e) Speed-flow validation MAE surface");
cb=colorbar;
xlim([5,115]);
xticks([5,10,20,40,60,80,100,115]);
ylim([0, 650]);
yticks([0,150,300,450,600,650]);
 clim([0 350]); cb.Ticks = (0:50:350);

nexttile;
[thetaMidVal, thetaErrVal] = circularBinnedMean(valBearing, valAbsResidualOnly, 18);

polarplot([thetaMidVal; thetaMidVal(1)], ...
          [thetaErrVal; thetaErrVal(1)], ...
          "-o", "LineWidth", 1.3);

pax = gca;

set(pax, ...
    "FontName", FIG_FONT_NAME, ...
    "FontSize", 16, ...
    "LineWidth", 1.3);

% title("(f) Directional validation-error profile"

applyFigureStyle(fig11, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig11, outputFolder, "Figure_11_validation_error_decomposition", SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);

%% ===================== FIGURE 12: VALIDATION DIAGNOSTICS ===============

fig12 = figure(12); clf(fig12); set(fig12, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

nexttile;
valLeverageSample = sampleIndex((1:numel(valEdges))', min(12000, numel(valEdges)));
scatter(valFeatureLeverage(valLeverageSample), ...
        valAbsResidualOnly(valLeverageSample), ...
        12, valConfidence(valLeverageSample), "filled");
xlabel("Val. feature-space leverage proxy");
ylabel("Absolute residual (veh·h^{-1})");
% title("(a) Validation leverage-error-confidence phase");
grid on; 
cb=colorbar;
 clim([0 1]); cb.Ticks = (0:0.2:1);

xlim([0 12]);
xticks(0:2:12);
ylim([0 500]);
yticks(0:100:500);


nexttile;
[xTargetVal, yAbsTargetVal] = binnedMeanCurve(valTargetY, valAbsResidualOnly, 14);
[~, yOverTargetVal] = binnedMeanCurve(valTargetY, double(valSignedResidual > 0), 14);
yyaxis left;
plot(xTargetVal, yAbsTargetVal, "-o", "LineWidth", 1.4);
ylabel("Mean absolute res. (veh·h^{-1})");

ylim([0 120]);
yticks(0:20:120);

yyaxis right;
plot(xTargetVal, yOverTargetVal, "-s", "LineWidth", 1.4);
ylabel("Overprediction share");

ylim([0 1]);
yticks(0:0.2:1);

xlabel("Normalized log-flow target");
% title("(b) Target-scale validation overprediction");
grid on;

xlim([0 1.2]);
xticks(0:0.3:1.2);

nexttile;
valClassCounts = accumarray(valClassID, 1, [numClasses, 1], @sum, 0);
[~, idxValClassRank] = topK(valClassCounts, min(12, numClasses));
classValMAE = nan(numel(idxValClassRank), 1);
classValBias = nan(numel(idxValClassRank), 1);
for i = 1:numel(idxValClassRank)
    idx = valClassID == idxValClassRank(i);
    classValMAE(i) = mean(valAbsResidualOnly(idx), "omitnan");
    classValBias(i) = mean(valSignedResidual(idx), "omitnan");
end
yyaxis left;
plot(1:numel(idxValClassRank), classValMAE, "-o", "LineWidth", 1.4);
ylabel("Class-wise validation MAE");
ylim([0,40]);
yticks(0:10:40);
yyaxis right;
plot(1:numel(idxValClassRank), classValBias, "-s", "LineWidth", 1.4);
ylabel("Class-wise validation bias");

ylim([-20 5]);
yticks(-20:5:5);

set(gca, "XTick", 1:numel(idxValClassRank), ...
         "XTickLabel", classNames(idxValClassRank), ...
         "XTickLabelRotation", 45);
% title("(c) Road-class validation error profile");
grid on;


nexttile;
agreementSample = sampleIndex((1:numel(valEdges))', min(12000, numel(valEdges)));
agreementBiasMean = mean(valSignedResidual, "omitnan");
agreementBiasStd = std(valSignedResidual, 0, "omitnan");
upperLoA = agreementBiasMean + 1.96 * agreementBiasStd;
lowerLoA = agreementBiasMean - 1.96 * agreementBiasStd;
scatter(valMeanAgreement(agreementSample), ...
        valSignedResidual(agreementSample), ...
        12, valConfidence(agreementSample), "filled"); hold on;
yline(agreementBiasMean, "-", "LineWidth", 1.2);
yline(upperLoA, "--", "LineWidth", 1.0);
yline(lowerLoA, "--", "LineWidth", 1.0);
xlabel("Mean of pred. and obs. flow (veh·h^{-1})");
ylabel("Pred.-obs. flow (veh·h^{-1})");
% title("(d) Validation Bland-Altman agreement");
grid on; 
cb=colorbar;
 clim([0 1]); cb.Ticks = (0:0.2:1);

xlim([0 600]);
xticks(0:150:600);
ylim([-600 400]);
yticks(-600:200:400);

nexttile;
topHeatClasses = idxValClassRank;
valHeat = nan(numel(topHeatClasses), numel(unique(valCameraExposure)));
exposureLevels = unique(valCameraExposure);
for i = 1:numel(topHeatClasses)
    for j = 1:numel(exposureLevels)
        idx = valClassID == topHeatClasses(i) & valCameraExposure == exposureLevels(j);
        if any(idx)
            valHeat(i, j) = mean(valAbsResidualOnly(idx), "omitnan");
        end
    end
end
imagesc(exposureLevels, 1:numel(topHeatClasses), valHeat);
cb=colorbar;
 clim([0 80]); cb.Ticks = (0:20:80);
set(gca, "YTick", 1:numel(topHeatClasses), ...
         "YTickLabel", classNames(topHeatClasses), ...
         "TickLabelInterpreter", "none");
xlabel("Endpoint camera exposure");
ylabel("Road class");
% title("(e) Validation MAE heatmap by class and exposure");

xlim([0 1]);
xticks(0:0.5:1);

nexttile;
valInfluenceProxy = normalize01(valAbsResidualOnly) .* normalize01(valFeatureLeverage) .* ...
                    (1 + normalize01(valUncertainty));
[sortedInfluence, idxInf] = sort(valInfluenceProxy, "descend");
topInfN = min(250, numel(sortedInfluence));
plot(1:topInfN, sortedInfluence(1:topInfN), "LineWidth", 1.4); hold on;
plot(1:topInfN, normalize01(valAbsResidualOnly(idxInf(1:topInfN))), "LineWidth", 1.4);
plot(1:topInfN, normalize01(valFeatureLeverage(idxInf(1:topInfN))), "LineWidth", 1.4);
xlabel("Ranked validation edge");
ylabel("Normalized score");
legend(["Influence proxy", "Abs. residual", "Feature leverage"], "Location", "best");
% title("(f) Validation influence-proxy ranking");
grid on;

xlim([0 300]);
xticks(0:100:300);
ylim([0 1]);
yticks(0:0.2:1);


applyFigureStyle(fig12, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig12, outputFolder, "Figure_12_validation_structural_generalization", SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);

%% ===================== FIGURE 13: NEW VALIDATION GROUP =================

fig13 = figure(13); clf(fig13); set(fig13, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

validValNeighbor = isfinite(valNeighborSignedResidualOnly) & ...
                   isfinite(valNeighborAbsResidualOnly);

nexttile;
valTopoSample = sampleIndex(find(validValNeighbor), min(12000, nnz(validValNeighbor)));
scatter(valSignedResidual(valTopoSample), ...
        valNeighborSignedResidualOnly(valTopoSample), ...
        12, valLineDegree(valTopoSample), "filled");
xlabel("Val. signed residual (veh·h^{-1})");
ylabel("Neigh.-mean signed res. (veh·h^{-1})");
% title("(a) Validation residual line-graph lag");
grid on; 
cb=colorbar;
 clim([0 10]); cb.Ticks = (0:2:10);

xlim([-600 300]);
xticks(-600:300:300);
ylim([-500 250]);
yticks(-500:250:250);


nexttile;
sameSignFlag = double(sign(valSignedResidual) == sign(valNeighborSignedResidualOnly));
sameSignFlag(~validValNeighbor) = NaN;

residualContrast = abs(valSignedResidual - valNeighborSignedResidualOnly);
residualContrast(~validValNeighbor) = NaN;

[xNeighAbs, ySameSign] = binnedMeanCurve(valNeighborAbsResidualOnly, sameSignFlag, 14);
[~, yContrast] = binnedMeanCurve(valNeighborAbsResidualOnly, residualContrast, 14);

yyaxis left;
plot(xNeighAbs, ySameSign, "-o", "LineWidth", 1.4);
ylabel("Res. sign-coherence prob.");

ylim([0.5 0.75]);
yticks(0.5:0.05:0.75);


yyaxis right;
plot(xNeighAbs, yContrast, "-s", "LineWidth", 1.4);
ylabel("Mean res. contrast (veh·h^{-1})");

ylim([0 100]);
yticks(0:20:100);


xlabel("Neigh.-mean abs. res. (veh·h^{-1})");
% title("(b) Neighborhood residual sign-coherence");
grid on;

xlim([0 150]);
xticks(0:50:150);

nexttile;
[xDirectSupportVal, yAbsByDirectSupport] = binnedMeanCurve(valDirectSupport, valAbsResidualOnly, 14);
[~, yNeighborByDirectSupport] = binnedMeanCurve(valDirectSupport, valNeighborObs, 14);

yyaxis left;
plot(xDirectSupportVal, yAbsByDirectSupport, "-o", "LineWidth", 1.4);
ylabel("Mean abs. res. (veh·h^{-1})");

ylim([0 120]);
yticks(0:20:120);


yyaxis right;
plot(xDirectSupportVal, yNeighborByDirectSupport, "-s", "LineWidth", 1.4);
ylabel("Mean neighbor obs. cov.");

ylim([0.4 0.7]);
yticks(0.4:0.1:0.7);

xlabel("log(1 + validation direct support)");
% title("(c) Support-driven residual attenuation");
grid on;

xlim([0 10]);
xticks(0:2:10);


nexttile;
skewVal = nan(numel(idxValClassRank), 1);
kurtVal = nan(numel(idxValClassRank), 1);
for i = 1:numel(idxValClassRank)
    idx = valClassID == idxValClassRank(i);
    r = valSignedResidual(idx);
    r = r(isfinite(r));
    if numel(r) >= 4
        rc = r - mean(r);
        sr = std(r);
        if sr > 0
            skewVal(i) = mean((rc / sr) .^ 3);
            kurtVal(i) = mean((rc / sr) .^ 4);
        end
    end
end
yyaxis left;
plot(1:numel(idxValClassRank), skewVal, "-o", "LineWidth", 1.4);
ylabel("Residual skewness");
ylim([-8 2]);
yticks(-8:2:2);

yyaxis right;
plot(1:numel(idxValClassRank), kurtVal, "-s", "LineWidth", 1.4);

ylim([0 60]);
yticks(0:10:60);

ylabel("Residual kurtosis");
set(gca, "XTick", 1:numel(idxValClassRank), ...
         "XTickLabel", classNames(idxValClassRank), ...
         "XTickLabelRotation", 45);
% title("(d) Class-wise residual shape statistics");
grid on;


nexttile;
[xTopoGrid, yUncGrid, zTopoUncErrGrid] = twoDimensionalBinnedMeanGrid( ...
    valLineDegree, valUncertainty, valAbsResidualOnly, 18, 18);
imagesc(xTopoGrid, yUncGrid, zTopoUncErrGrid);
set(gca, "YDir", "normal");
xlabel("Validation line-graph degree");
ylabel("Validation uncertainty proxy");
% title("(e) Topology-uncertainty MAE surface");
cb=colorbar;
 clim([0 160]); cb.Ticks = (0:40:160);
ylim([0.05, 0.5]);
yticks([0.05,0.1,0.2,0.3,0.4,0.5]);


nexttile;

[xNeiObsGrid2, yConfGrid2, zNeiConfRelErrGrid] = twoDimensionalBinnedMeanGrid( ...
    valNeighborObs, valConfidence, valRelativeAbsResidual, 18, 18);

imagesc(xNeiObsGrid2, yConfGrid2, zNeiConfRelErrGrid);
set(gca, "YDir", "normal");

xlabel("Neighbor obs. coverage");
ylabel("Val. reconstruction conf.");
% title("(f) Observation-confidence relative-error surface");
cb=colorbar;
 clim([0 16]); cb.Ticks = (0:2:16);
ylim([0.15, 0.95]);
yticks([0.15,0.3,0.45,0.6,0.75,0.9,0.95]);


applyFigureStyle(fig13, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig13, outputFolder, "Figure_13_validation_residual_topology", SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);


fprintf('\n=== Controlled experiments (Figures 14-16) ===\n');
revisionTimer = tic;
mainRngAfterPlots = rng;
cfg = struct('epochs',NUM_EPOCHS,'hidden',HIDDEN_DIM,'batch',MINI_BATCH_SIZE, ...
    'init',INIT_WEIGHT_SCALE,'lr',LEARNING_RATE,'phys',LAMBDA_PHYS,'l2',L2_REG, ...
    'dropout',DROPOUT_RATE,'noise',INPUT_NOISE_STD,'beta1',ADAM_BETA1, ...
    'beta2',ADAM_BETA2,'adamEps',ADAM_EPS);
R = struct();
R.q = qMeanVehPerHour; R.count = edgeDirectCount; R.E = E;
R.o = originNodeIdx; R.d = destNodeIdx; R.cam = hasCamera;
R.rate = nodeCameraRateVehPerHour; R.C = classOneHot; R.class = classID;
R.A = A_line; R.Ar = A_row; R.Up = A_up_row; R.Down = A_down_row;
R.M = M_cons; R.w = nodeConsWeight; R.degree = lineDegree;
R.lon = edgeMidLon; R.lat = edgeMidLat; R.nlon = nodeLon; R.nlat = nodeLat;
R.geom = continuousFeatures(:,1:5); R.ndeg = continuousFeatures(:,15:16);
R.train = trainEdges(:); R.val = valEdges(:); R.test = testEdges(:);
R.minSupport = MIN_DIRECT_TRANSITIONS_FOR_SUPERVISION;
R.dayHours = DAY_SECONDS/3600;
mainModel = struct('W1',W1,'b1',b1,'W2',W2,'b2',b2);
baseScaler = struct('mu',muFeat,'sd',sdFeat,'logScale',flowLogScale,'physScale',qScalePhys);
refTest = R.q(R.test);
primaryMetrics = revisionMetrics(qPredVehPerHour(R.test),refTest);

%% Reference models and component ablations (same held-out test links)

baseNames = ["Class median";"Neighbor mean";"Spatial IDW";"Graph diffusion"; ...
    "Linear";"Plain MLP";"Global median";"Proposed"];
basePred = nan(E,numel(baseNames));
basePred(:,1) = revisionClassMedian(R.q,R.class,R.train,numClasses);
qTrainOnly = zeros(E,1); qTrainOnly(R.train)=R.q(R.train);
trainMask = false(E,1); trainMask(R.train)=true;
trainNeighborN = R.A*double(trainMask);
basePred(:,2) = basePred(:,1);
hasKnownNeighbor = trainNeighborN>0;
neighborSum = R.A*qTrainOnly;
basePred(hasKnownNeighbor,2) = neighborSum(hasKnownNeighbor)./trainNeighborN(hasKnownNeighbor);
basePred(R.test,3) = revisionIDW(R.lon,R.lat,R.q,R.train,R.test,8);

linearCoef = pinv(X(R.train,:))*targetY(R.train);

qDiff=basePred(:,1); qDiff(R.train)=R.q(R.train);
for jj=1:1000
    qNext=R.Ar*qDiff;
    qNext(R.degree==0)=qDiff(R.degree==0);
    qNext(R.train)=R.q(R.train);
    
    qNext=0.5*qDiff+0.5*qNext;
    if norm(qNext-qDiff,inf)<=1e-8*max(1,norm(qDiff,inf))
        qDiff=qNext; break;
    end
    qDiff=qNext;
end
basePred(:,4)=qDiff;
basePred(:,5) = expm1(min(max(X*linearCoef,0)*flowLogScale,30));

cfgPlain = cfg; cfgPlain.phys = 0;
plainCols = [1:9,18:P];
fprintf('Baseline: plain MLP\n');
basePred(:,6) = revisionTrain(X(:,plainCols),targetY,R.train,R.M,R.w, ...
    flowLogScale,qScalePhys,cfgPlain,primaryRngState);

basePred(:,7) = median(R.q(R.train));
basePred(:,8) = qPredVehPerHour;
baseMetrics = nan(numel(baseNames),2);

for j=1:numel(baseNames)
    baseMetrics(j,:) = revisionMetrics(basePred(R.test,j),refTest);
end

abNames = ["No physics";"No neighbor flow";"No line-graph";"No camera rates"; ...
    "No camera features";"No perturbation";"No dropout"];
abPred = nan(E,numel(abNames));

for j=1:numel(abNames)
    fprintf('Ablation %d/%d: %s\n',j,numel(abNames),abNames(j));
    acfg = cfg; keep = 1:P;
    switch j
        case 1, acfg.phys=0;
        case 2, keep=setdiff(keep,10:12,'stable'); 
        case 3, keep=setdiff(keep,10:15,'stable');
        case 4, keep=setdiff(keep,8:9,'stable'); 
        case 5, keep=setdiff(keep,7:9,'stable'); 
        case 6, acfg.noise=0;
        case 7, acfg.dropout=0;
    end
    abPred(:,j)=revisionTrain(X(:,keep),targetY,R.train,R.M,R.w, ...
        flowLogScale,qScalePhys,acfg,primaryRngState);
end

abMetrics = nan(numel(abNames),2);
for j=1:numel(abNames)
    abMetrics(j,:)=revisionMetrics(abPred(R.test,j),refTest);
end
abDelta = 100*(abMetrics./max(primaryMetrics,eps)-1);


comparisonNames=[baseNames(1:end-1);abNames];
comparisonPred=[basePred(R.test,1:end-1),abPred(R.test,:)];
blockXY=[floor((R.lon(R.test)-min(R.lon))/0.02), ...
         floor((R.lat(R.test)-min(R.lat))/0.02)];
[~,~,blockID]=unique(blockXY,'rows');
[pairedEffect,pairedP,pairedHolm,nSpatialBlocks]=revisionPairedBlocks( ...
    comparisonPred,qPredVehPerHour(R.test),refTest,blockID,9999,1001);

%% Five runs: fixed stratified split, independent training randomness
seedList = RANDOM_SEED + (0:4);
seedMetrics = nan(5,6); seedRuntime = nan(5,1);
seedMetrics(1,:)=[trainRMSE,trainMAE,valRMSE,valMAE,testRMSE,testMAE];
seedRuntime(1)=primaryTrainingSeconds;
for j=2:5
    fprintf('Independent MLP run: seed %d\n',seedList(j));
    ts=tic;
    qSeed=revisionTrain(X,targetY,R.train,R.M,R.w,flowLogScale,qScalePhys,cfg,seedList(j));
    seedRuntime(j)=toc(ts);
    seedMetrics(j,:)=[revisionMetrics(qSeed(R.train),R.q(R.train)), ...
        revisionMetrics(qSeed(R.val),R.q(R.val)),revisionMetrics(qSeed(R.test),refTest)];
end
seedMean=mean(seedMetrics,1); seedSD=std(seedMetrics,0,1);

%% Speed-imputation audit: hold out measured speeds, retain original imputation

rng(2026);
speedTrain=[]; speedTest=[];
for j=1:numClasses
    ix=find(validSpeed & classID==j); ix=ix(randperm(numel(ix)));
    if numel(ix)>=5
        nh=max(1,floor(0.2*numel(ix)));
        speedTest=[speedTest;ix(1:nh)]; %#ok<AGROW>
        speedTrain=[speedTrain;ix(nh+1:end)]; %#ok<AGROW>
    else
        speedTrain=[speedTrain;ix]; %#ok<AGROW>
    end
end
speedMed=revisionClassMedian(speedObsKmh,classID,speedTrain,numClasses);
speedGeom=revisionGeometrySpeed(speedObsKmh,classID,edgeLengthLog,speedTrain,speedMed,numClasses);
speedFallbackMetrics=[revisionMetrics(speedMed(speedTest),speedObsKmh(speedTest)); ...
    revisionMetrics(speedGeom(speedTest),speedObsKmh(speedTest))];

%% Spatially separated west/east corridor holdout (same local evaluation set)

lonCut=[localPercentile(R.lon(R.test),25),localPercentile(R.lon(R.test),75)];
spaceMetrics=nan(2,2,2); spaceCounts=zeros(2,2); spatialBuffer=0.01;
for j=1:2
    if j==1
        evalLocal=R.test(R.lon(R.test)<=lonCut(j));
        take=R.nlon(R.o(R.train))>lonCut(j)+spatialBuffer & ...
             R.nlon(R.d(R.train))>lonCut(j)+spatialBuffer;
    else
        evalLocal=R.test(R.lon(R.test)>=lonCut(j));
        take=R.nlon(R.o(R.train))<lonCut(j)-spatialBuffer & ...
             R.nlon(R.d(R.train))<lonCut(j)-spatialBuffer;
    end
    tr=R.train(take); spaceCounts(j,:)=[numel(tr),numel(evalLocal)];
    if isempty(tr)||isempty(evalLocal), continue; end
    fprintf('Spatially separated corridor %d\n',j);
    [xs,ys,ss]=revisionFeatures(R,R.q,tr,R.cam,R.rate,[]);
    qs=revisionTrain(xs,ys,tr,R.M,R.w,ss.logScale,ss.physScale,cfg,primaryRngState);
    spaceMetrics(j,1,:)=reshape(revisionMetrics(qPredVehPerHour(evalLocal),R.q(evalLocal)),1,1,2);
    spaceMetrics(j,2,:)=reshape(revisionMetrics(qs(evalLocal),R.q(evalLocal)),1,1,2);
end

%% Record-disjoint sensitivity audit (Figure 16a and text output)

sourceAuditMetrics=nan(2,2); sourceAuditCounts=[sourceTrajA sourceTrajB 0 0];
sourceExposure16=[0 0.5 1];
sourceMAE16=nan(3,2); sourceN16=zeros(3,1);
if sourceTrajA>0 && sourceTrajB>0
    fracA=sourceTrajA/(sourceTrajA+sourceTrajB); fracB=1-fracA;
    qA=sourceEdgeCountA/(R.dayHours*fracA);
    qB=sourceEdgeCountB/(R.dayHours*fracB);
    camRateA=sourceCamCountA/(R.dayHours*fracA);
    trA=R.train(sourceEdgeCountA(R.train)>=R.minSupport & qA(R.train)>0);

    teB=R.test;
    sourceAuditCounts(3:4)=[numel(trA),numel(teB)];
    if ~isempty(trA)&&~isempty(teB)
        fprintf('Record-disjoint trajectory-source audit\n');
        [xa,ya,sa]=revisionFeatures(R,qA,trA,R.cam,camRateA,[]);
        qa=revisionTrain(xa,ya,trA,R.M,R.w,sa.logScale,sa.physScale,cfg,primaryRngState);
        sourceAuditMetrics(1,:)=revisionMetrics(qPredVehPerHour(teB),qB(teB));
        sourceAuditMetrics(2,:)=revisionMetrics(qa(teB),qB(teB));
        % Both fits are evaluated against the SAME B-record reference, with
        % no filtering on B counts. A-only excludes B records from fitting.
        for is16=1:3
            ee16=teB(edgeCameraExposure(teB)==sourceExposure16(is16));
            sourceN16(is16)=numel(ee16);
            if ~isempty(ee16)
                sourceMAE16(is16,:)=[mean(abs(qPredVehPerHour(ee16)-qB(ee16))), ...
                    mean(abs(qa(ee16)-qB(ee16)))];
            end
        end
    end
end

%% Closure stress test: zero predicted flow on selected links, no rerouting

closureFractions=[0.01 0.02 0.04 0.06 0.08 0.10];
[~,closureOrder]=sort(qPredVehPerHour,'descend');
closureDelta=nan(numel(closureFractions),2);
for j=1:numel(closureFractions)
    shut=closureOrder(1:min(E,max(1,round(E*closureFractions(j)))));
    affected=unique([R.o(shut);R.d(shut)]);
    qPair=[qPredVehPerHour,abPred(:,1)];
    qClosed=qPair; qClosed(shut,:)=0;
    r0=R.w.*(R.M*qPair); r1=R.w.*(R.M*qClosed);
    closureDelta(j,:)=sqrt(mean(r1(affected,:).^2,1))-sqrt(mean(r0(affected,:).^2,1));
end

%% ===================== FIGURE 14 ========================================
fig14=figure(14); clf(fig14); set(fig14,'Color','w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
nexttile;

baseDisplayIdx = [1 7 3 5 6 8];
bar(baseMetrics(baseDisplayIdx,:),'grouped'); xticks(1:numel(baseDisplayIdx));
xticklabels(baseNames(baseDisplayIdx)); xtickangle(35);
xlabel('Selected baselines (see full comparison table)');
ylabel('Test error (veh·h^{-1})'); legend('RMSE','MAE','Location','best'); grid on;
% title('(a) Selected baseline comparison');

ylim([0 100]);
yticks(0:20:100);

nexttile;
bar(abDelta,'grouped'); yline(0,'k:'); xticks(1:numel(abNames)); xticklabels(abNames); xtickangle(40);
ylabel('Test error change (%)'); legend('RMSE','MAE','Location','best'); grid on;

ylim([-20 20]);
yticks(-20:10:20);

% title('(b) Individual component ablation');
nexttile;
seedPlot=[seedMean([1 3 5]);seedMean([2 4 6])]';
seedErr=[seedSD([1 3 5]);seedSD([2 4 6])]';
bh=bar(seedPlot,'grouped'); hold on;
for j=1:2
    errorbar(bh(j).XEndPoints,seedPlot(:,j),seedErr(:,j),'k.','LineWidth',1.2,'CapSize',6);
end
xticks(1:3); xticklabels({'Train','Validation','Test'});
ylabel('Five-run error (veh·h^{-1})'); legend(bh,{'RMSE','MAE'},'Location','best'); grid on;
% title('(c) Five independent training runs, mean and SD');

ylim([0 50]);
yticks(0:10:50);

nexttile;
bar(speedFallbackMetrics,'grouped'); xticks(1:2); xticklabels({'Class median','Class + length'});
ylabel('Held-out speed error (km·h^{-1})'); legend('RMSE','MAE','Location','best'); grid on;
% title('(d) Speed fallback audit');

ylim([0 20]);
yticks(0:5:20);

nexttile;
bar([spaceMetrics(:,1,1),spaceMetrics(:,2,1),spaceMetrics(:,1,2),spaceMetrics(:,2,2)],'grouped');
xticks(1:2); xticklabels({'West','East'}); ylabel('Local test error (veh·h^{-1})');
legend('Original RMSE','Separated RMSE','Original MAE','Separated MAE','Location','best'); grid on;
% title('(e) Buffered spatial holdout');

ylim([0 80]);
yticks(0:20:80);

nexttile;
plot(100*closureFractions,closureDelta(:,1),'-o','LineWidth',1.4); hold on;
plot(100*closureFractions,closureDelta(:,2),'-s','LineWidth',1.4); yline(0,'k:');
xlabel('Closed links (%)'); ylabel('\Deltanodal RMS imbalance (veh·h^{-1})');
legend('Proposed','No physics','Location','best'); grid on;

ylim([-40 0]);
yticks(-40:10:0);

xlim([0 10]);
xticks(0:2:10);


% title('(f) Frozen-flow closure stress test');

applyFigureStyle(fig14,FIG_FONT_NAME,FIG_FONT_SIZE);
saveFigureIfNeeded(fig14,outputFolder,"Figure_14_baselines_ablation_robustness",SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);

%% Camera layout and evidence degradation

camList=find(R.cam); nCam=numel(camList);
rng(2027); camOrder=camList(randperm(nCam));
removalFrac=[0 0.10 0.20 0.30 0.40 0.50];
removalMetrics=nan(numel(removalFrac),2); removalMetrics(1,:)=primaryMetrics;
retainedTrain=zeros(numel(removalFrac),1); retainedTrain(1)=numel(R.train);
removalActual=zeros(size(removalFrac));
qLast=qPredVehPerHour; lastExposure=edgeCameraExposure; lastSupport=neighborObsAll;
for j=2:numel(removalFrac)
    nRemove=min(nCam-1,max(1,round(nCam*removalFrac(j))));
    if nRemove<1, continue; end
    removed=camOrder(1:nRemove); removalActual(j)=nRemove/nCam;
    fprintf('Random nested camera masking: %.1f%%\n',100*removalActual(j));
    [qr,~,~,~,tr,~,~,ex,sup]=revisionCameraFit(R,removed,cfg,primaryRngState);
    retainedTrain(j)=numel(tr);
    removalMetrics(j,:)=revisionMetrics(qr(R.test),refTest);
    qLast=qr; lastExposure=ex; lastSupport=sup;
end


incident=abs(R.M)*R.C;
[~,camDomClass]=max(incident(camList,:),[],2);
classCamCounts=accumarray(camDomClass,1,[numClasses,1]);
[~,camClassOrder]=sort(classCamCounts,'descend');
camClassOrder=camClassOrder(classCamCounts(camClassOrder)>0);
camClassOrder=camClassOrder(1:min(4,numel(camClassOrder)));
classRemoval=nan(numel(camClassOrder),2); classRemovalMAE=classRemoval;
classRemoveCount=zeros(numel(camClassOrder),1);
for j=1:numel(camClassOrder)
    eligible=camList(camDomClass==camClassOrder(j));
    nn=min([numel(eligible),max(1,round(0.20*nCam)),nCam-1]);
    if nn<1, continue; end

    [~,ii]=sort(R.rate(eligible),'descend');
    removed=eligible(ii(1:nn)); classRemoveCount(j)=nn;
    fprintf('Class-targeted camera masking: %s (%d cameras)\n',classNames(camClassOrder(j)),nn);
    qr=revisionCameraFit(R,removed,cfg,primaryRngState);
    qRandom=revisionCameraFit(R,camOrder(1:nn),cfg,primaryRngState);
    mm=[revisionMetrics(qr(R.test),refTest);revisionMetrics(qRandom(R.test),refTest)];
    classRemoval(j,:)=mm(:,1)'; classRemovalMAE(j,:)=mm(:,2)';
end


strataDeg=ones(E,1); strataDeg(R.degree>0)=2; strataDeg(lastSupport>0)=3;
exLevels=[0 0.5 1]; supportChange=nan(3,3); supportN=zeros(3,3);
errIncrease=abs(qLast(R.test)-refTest)-abs(qPredVehPerHour(R.test)-refTest);
for j=1:3
    for k=1:3
        take=strataDeg(R.test)==j & lastExposure(R.test)==exLevels(k);
        supportN(j,k)=nnz(take);
        if any(take), supportChange(j,k)=mean(errIncrease(take)); end
    end
end

%% Upstream matching-error sensitivity with fixed reference targets

corruptFrac=[0 0.05 0.10 0.15 0.20 0.25];
corruptMAE=nan(numel(corruptFrac),2); corruptRMSE=corruptMAE;
corruptMAE(1,:)=primaryMetrics(2); corruptRMSE(1,:)=primaryMetrics(1);
for j=2:numel(corruptFrac)
    fprintf('Aggregate transition corruption: %.0f%%\n',100*corruptFrac(j));
    for k=1:2
        qp=revisionCorrupt(R,corruptFrac(j),k,2028);
        tr=R.train(round(qp(R.train)*R.dayHours)>=R.minSupport & qp(R.train)>0);
        if isempty(tr), continue; end
        [xp,yp,sp]=revisionFeatures(R,qp,tr,R.cam,R.rate,[]);
        qCor=revisionTrain(xp,yp,tr,R.M,R.w,sp.logScale,sp.physScale,cfg,primaryRngState);
        mm=revisionMetrics(qCor(R.test),refTest);
        corruptRMSE(j,k)=mm(1); corruptMAE(j,k)=mm(2);
    end
end

%% Local camera failure and pseudo-restoration (frozen decoder)

incidentTest=abs(R.M)*double(ismember((1:E)',R.test));
incidentTrain=abs(R.M)*double(trainMask);
eligCam=camList(incidentTest(camList)>=3 & incidentTrain(camList)>=1);
probeCam=revisionRankSample(eligCam,nodeCameraVulnerability,40);
failureMAE=nan(numel(probeCam),1);

failureByZone=nan(numel(probeCam),3);
failureZoneN=zeros(numel(probeCam),3);
for j=1:numel(probeCam)
    ci=probeCam(j);
    [qMasked,trMasked,camMasked,rateMasked]=revisionMask(R,ci);
    xm=revisionFeatures(R,qMasked,trMasked,camMasked,rateMasked,baseScaler);
    qm=revisionPredict(xm,mainModel,baseScaler.logScale);
    ee=R.test(R.o(R.test)==ci | R.d(R.test)==ci);
    failureMAE(j)=mean(abs(qm(ee)-R.q(ee)))-mean(abs(qPredVehPerHour(ee)-R.q(ee)));
    incidentEdge = (R.o==ci | R.d==ci);
    withheldTrain = false(E,1);
    withheldTrain(setdiff(R.train,trMasked)) = true;
    adjacentEdge = (R.A*double(withheldTrain)>0) & ~incidentEdge;
    zoneMask = [incidentEdge,adjacentEdge,~(incidentEdge|adjacentEdge)];
    deltaLocal = abs(qm(R.test)-refTest)-abs(qPredVehPerHour(R.test)-refTest);
    for iz=1:3
        zoneUse = zoneMask(R.test,iz) & isfinite(deltaLocal);
        failureZoneN(j,iz)=nnz(zoneUse);
        if any(zoneUse), failureByZone(j,iz)=mean(deltaLocal(zoneUse)); end
    end
end
failureZoneMedian=nan(1,3); failureZoneQ25=nan(1,3); failureZoneQ75=nan(1,3);
for iz=1:3
    failureZoneQ25(iz)=localPercentile(failureByZone(:,iz),25);
    failureZoneMedian(iz)=localPercentile(failureByZone(:,iz),50);
    failureZoneQ75(iz)=localPercentile(failureByZone(:,iz),75);
end


nHide=min(nCam-1,max(1,round(0.25*nCam)));
restoreNodes=[]; restoreGain=[]; degradedCandidate=zeros(N,1);
restoreOutcomeShare=nan(0,3);
if nHide>=1
    hiddenCam=camOrder(1:nHide);
    fprintf('Pseudo-restoration reference fit (%d hidden cameras)\n',nHide);
    [qDeg,modDeg,scDeg,qAvail,trDeg,camDeg,rateDeg]=revisionCameraFit(R,hiddenCam,cfg,primaryRngState);
    qAvailTrain=zeros(E,1); qAvailTrain(trDeg)=qAvail(trDeg);
    distDeg=nearestPointDistanceKmBlock(R.nlon,R.nlat,R.nlon(camDeg),R.nlat(camDeg),1000);
    degradedCandidate=normalize01(normalize01(abs(R.M)*qDeg).*double(~camDeg).* ...
        (1+normalize01(abs(R.M*qAvailTrain))).*(1+normalize01(distDeg)));
    eligRestore=intersect(hiddenCam,eligCam,'stable');
    if isempty(modDeg), eligRestore=zeros(0,1); end
    restoreNodes=revisionRankSample(eligRestore,degradedCandidate,40);
    restoreGain=nan(numel(restoreNodes),1);
    restoreOutcomeShare=nan(numel(restoreNodes),3);
    for j=1:numel(restoreNodes)
        ci=restoreNodes(j); remaining=setdiff(hiddenCam,ci,'stable');
        [qRest,trRest,camRest,rateRest]=revisionMask(R,remaining);
        xr=revisionFeatures(R,qRest,trRest,camRest,rateRest,scDeg);
        qRestored=revisionPredict(xr,modDeg,scDeg.logScale);
        ee=R.test(R.o(R.test)==ci | R.d(R.test)==ci);
        restoreGain(j)=mean(abs(qDeg(ee)-R.q(ee)))-mean(abs(qRestored(ee)-R.q(ee)));
        gainEdge = abs(qDeg(ee)-R.q(ee))-abs(qRestored(ee)-R.q(ee));
        gainEdge = gainEdge(isfinite(gainEdge));
        if ~isempty(gainEdge)
            tolGain = 1e-10*max(1,max(abs([qDeg(ee);qRestored(ee);R.q(ee)])));
            restoreOutcomeShare(j,:) = 100*[mean(gainEdge>tolGain), ...
                mean(abs(gainEdge)<=tolGain),mean(gainEdge< -tolGain)];
        end
    end
end

restoreOutcomeGroup=nan(3,3); restoreGroupN=zeros(3,1);
if ~isempty(restoreNodes)
    rankRestore=revisionRanks(degradedCandidate(restoreNodes));
    groupRestore=min(3,max(1,1+floor(3*(rankRestore-0.5)/numel(restoreNodes))));
    for ig=1:3
        goodRestore=(groupRestore==ig)&all(isfinite(restoreOutcomeShare),2);
        restoreGroupN(ig)=nnz(goodRestore);
        if any(goodRestore)
            restoreOutcomeGroup(ig,:)=mean(restoreOutcomeShare(goodRestore,:),1);
        end
    end
end
failureRho=revisionSpearman(nodeCameraVulnerability(probeCam),failureMAE);
restoreRho=revisionSpearman(degradedCandidate(restoreNodes),restoreGain);

%% ===================== FIGURE 15 ========================================
fig15=figure(15); clf(fig15); set(fig15,'Color','w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
nexttile;
plot(100*removalActual,100*(removalMetrics(:,1)/max(primaryMetrics(1),eps)-1),'-o','LineWidth',1.4); hold on;
plot(100*removalActual,100*(removalMetrics(:,2)/max(primaryMetrics(2),eps)-1),'-s','LineWidth',1.4);
xlabel('Cameras masked (%)'); ylabel('Test error change (%)'); legend('RMSE','MAE','Location','best'); grid on;
% title('(a) Random camera-evidence degradation');

xlim([0 60]);
xticks(0:10:60);

ylim([-50 150]);
yticks(-50:50:150);


nexttile;
bar(classRemovalMAE,'grouped'); xticks(1:numel(camClassOrder));
xticklabels(classNames(camClassOrder)+" ("+string(classRemoveCount)+")"); xtickangle(35);
ylabel('Test MAE (veh·h^{-1})'); legend('Class-targeted','Equal-count random','Location','best'); grid on;

ylim([0 40]);
yticks(0:10:40);


% title('(b) Road-class-targeted camera masking');
nexttile;

hold on;
maxSupportN15=max([supportN(:);1]);
maxSupportDelta15=max([abs(supportChange(isfinite(supportChange)));eps]);
for ir15=1:3
    for ic15=1:3
        rectangle('Position',[ic15-0.5 ir15-0.5 1 1], ...
            'EdgeColor',[0.80 0.80 0.80],'FaceColor','w');
        if supportN(ir15,ic15)>0 && isfinite(supportChange(ir15,ic15))
            bubbleSize15=65+600*supportN(ir15,ic15)/maxSupportN15;
            scatter(ic15,ir15,bubbleSize15,supportChange(ir15,ic15),'filled', ...
                'MarkerEdgeColor',[0.30 0.30 0.30]);
            text(ic15,ir15+0.32,sprintf('%+.1f',supportChange(ir15,ic15)), ...
                'HorizontalAlignment','center','VerticalAlignment','middle');
        else
            text(ic15,ir15,'--','HorizontalAlignment','center','Color',[0.45 0.45 0.45]);
        end
    end
end

cm15=[linspace(0.12,1,128)' linspace(0.40,1,128)' linspace(0.75,1,128)'; ...
      linspace(1,0.75,128)' linspace(1,0.16,128)' linspace(1,0.16,128)'];
colormap(gca,cm15); clim([-maxSupportDelta15 maxSupportDelta15]);
cb15=colorbar; cb15.Label.String='\DeltaMAE (veh·h^{-1})';

clim([-50 50]); cb.Ticks = -50:25:50;

xlim([0.5 3.5]); ylim([0.5 3.5]);
xticks(1:3); xticklabels(string(exLevels));
yticks(1:3); yticklabels({'No neighbor','Unsupported','Supported'});
set(gca,'YDir','normal','Box','on','Layer','top');
xlabel('Remaining endpoint exposure'); ylabel('Neighborhood support');
% title('(c) Observation-regime bubble matrix: error change and sample size');


nexttile;
plot(100*corruptFrac,corruptMAE(:,1),'-o','LineWidth',1.4); hold on;
plot(100*corruptFrac,corruptMAE(:,2),'-s','LineWidth',1.4);
xlabel('Pert. training trans. counts (%)'); ylabel('Test MAE (veh·h^{-1})');
legend('Count thinning','Adjacent reassignment','Location','best'); grid on;
% title('(d) Aggregate matching-error perturbation');

xlim([0 25]);
xticks(0:5:25);

ylim([21 25]);
yticks(21:1:25);


nexttile;
errorbar(1:3,failureZoneMedian,failureZoneMedian-failureZoneQ25, ...
    failureZoneQ75-failureZoneMedian,'o-','LineWidth',1.4,'CapSize',8);
hold on; yline(0,'k:');
xlim([0.7 3.3]); xticks(1:3); xticklabels({'Incident','One-hop','Remaining'});
xlabel('Test-link rel. to masked camera evidence'); ylabel('\DeltaMAE (veh·h^{-1})');


ylim([-10 30]);
yticks(-10:10:30);


grid on;
% title('(e) Spatial propagation of individual camera-evidence loss (median and IQR)');
nexttile;
bar(restoreOutcomeGroup,'stacked');
xticks(1:3); xticklabels({'Low rank','Middle rank','High rank'});
xlabel('Candidate-score tertile'); ylabel('Mean inc. test-link share (%)');
ylim([0 150]); yticks(0:20:100);
legend('Improved','Unchanged','Worsened','Location','best'); grid on;
% title('(f) Local error outcomes after historical camera restoration');
applyFigureStyle(fig15,FIG_FONT_NAME,FIG_FONT_SIZE);
saveFigureIfNeeded(fig15,outputFolder,"Figure_15_sensing_and_evidence_stress_tests",SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);

%% Diagnostic assessment using only training-available direct link support

alpha=[0.35 0.25 0.25 0.15]; beta=[0.40 0.30 0.30];
maskedDirect=zeros(E,1); maskedDirect(R.train)=edgeDirectCount(R.train);
confidenceParts=[normalize01(log1p(maskedDirect)),neighborSupportNorm, ...
    edgeCameraExposure,distanceSupportNorm];
confAvailable=normalize01(confidenceParts*alpha');
uncParts=[1-confAvailable,normalize01(featureLeverage),normalize01(localFlowDisagreement)];
uncAvailable=normalize01(uncParts*beta');
uncIndependent=normalize01(uncParts(:,2:3)*[0.5;0.5]);
absErr=abs(qPredVehPerHour-R.q);

calCuts=localQuantileVector(confAvailable(R.val),linspace(0,1,6));
calCuts(1)=-inf; calCuts(end)=inf;
cv=discretize(confAvailable(R.val),calCuts); ct=discretize(confAvailable(R.test),calCuts);
calVal=nan(5,1); calTest=nan(5,1); calN=zeros(5,1);
for j=1:5
    calVal(j)=mean(absErr(R.val(cv==j)));
    calTest(j)=mean(absErr(R.test(ct==j))); calN(j)=nnz(ct==j);
end

coverageGrid=0.1:0.1:1; riskCurves=nan(numel(coverageGrid),3);
[~,iu]=sort(uncAvailable(R.test),'ascend'); [~,ii]=sort(uncIndependent(R.test),'ascend');
for j=1:numel(coverageGrid)
    nr=max(1,round(coverageGrid(j)*numel(R.test)));
    riskCurves(j,:)=[mean(absErr(R.test(iu(1:nr)))),mean(absErr(R.test(ii(1:nr)))),primaryMetrics(2)];
end


confidencePartsFull=[directSupportNorm,neighborSupportNorm, ...
    edgeCameraExposure,distanceSupportNorm];
confReferenceFull=normalize01(confidencePartsFull*alpha');
alphaScoreChange=nan(numel(alphaFactors),4);
for j=1:numel(alphaFactors)
    for k=1:4
        a=alpha; a(k)=a(k)*alphaFactors(j); a=a/sum(a);
        cc=normalize01(confidenceParts*a');
        alphaRho(j,k)=revisionSpearman(cc(R.test),absErr(R.test));
        ccFull=normalize01(confidencePartsFull*a');
        alphaScoreChange(j,k)=mean(abs(ccFull-confReferenceFull));
    end
end


alphaTestDirect16=confidenceParts(R.test,1);
if all(alphaTestDirect16==0)
    alphaRho(:,1)=revisionSpearman(confidenceParts(R.test,2:4)*alpha(2:4)',absErr(R.test));
end
betaC=0:0.1:0.8; betaRho=nan(numel(betaC),2);
for j=1:numel(betaC)
    bb=[betaC(j),(1-betaC(j))/2,(1-betaC(j))/2]; uu=normalize01(uncParts*bb');
    betaRho(j,:)=[revisionSpearman(uu(R.test),confAvailable(R.test)), ...
        revisionSpearman(uu(R.test),absErr(R.test))];
end

trainingStrength=abs(R.M)*qTrainOnly;
nodeRankCorr=[revisionSpearman(nodeCameraVulnerability(camList),nodeTotalDegree(camList)), ...
    revisionSpearman(nodeCameraVulnerability(camList),trainingStrength(camList))];
nodeFailureCorr=[failureRho,revisionSpearman(nodeTotalDegree(probeCam),failureMAE), ...
    revisionSpearman(trainingStrength(probeCam),failureMAE)];


probeValid16=isfinite(failureMAE)&isfinite(nodeCameraVulnerability(probeCam)) & ...
    isfinite(nodeTotalDegree(probeCam))&isfinite(trainingStrength(probeCam));
probeEval16=probeCam(probeValid16); impactEval16=failureMAE(probeValid16);
rankScores16=[nodeCameraVulnerability(probeEval16),nodeTotalDegree(probeEval16), ...
    trainingStrength(probeEval16)];
nProbe16=numel(probeEval16);
rankBudget16=unique(max(1,round(nProbe16*(0.1:0.1:1))));
rankBudget16=rankBudget16(rankBudget16<=nProbe16);
rankImpact16=nan(numel(rankBudget16),3);
for ik16=1:numel(rankBudget16)
    for im16=1:3
        rankW16=revisionTopMembership(rankScores16(:,im16),rankBudget16(ik16));
        rankImpact16(ik16,im16)=sum(rankW16.*impactEval16)/rankBudget16(ik16);
    end
end


boundaryProxy=xor(nodeInDegree==0,nodeOutDegree==0);
interiorProxy=nodeInDegree>0 & nodeOutDegree>0;
nodeResidualPair=abs(R.M*[qPredVehPerHour,abPred(:,1),R.q]);
boundaryRMS=[sqrt(mean(nodeResidualPair(boundaryProxy,:).^2,1)); ...
             sqrt(mean(nodeResidualPair(interiorProxy,:).^2,1))];

%% ===================== FIGURE 16 ========================================
fig16=figure(16); clf(fig16); set(fig16,'Color','w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
nexttile;
bar(sourceMAE16,'grouped');
xticks(1:3); xticklabels(string(sourceExposure16));
xlabel('Endpoint camera exposure'); ylabel('MAE against B records (veh·h^{-1})');
legend('Full-record fit','A-only fit','Location','best'); grid on;

ylim([0 40]);
yticks(0:10:40);

% title('(a) Record-disjoint evaluation by camera exposure');
nexttile;
plot(100*coverageGrid,riskCurves(:,1),'-o','LineWidth',1.4); hold on;
plot(100*coverageGrid,riskCurves(:,2),'-s','LineWidth',1.4);
plot(100*coverageGrid,riskCurves(:,3),'k--','LineWidth',1.0);
xlabel('Retained test links (%)'); ylabel('Retained-link MAE (veh·h^{-1})');
legend('Full uncertainty','Without confidence','All-link reference','Location','best'); grid on;
% title('(b) Independent uncertainty signal in risk-coverage');


xlim([0 100]);
xticks(0:20:100);
ylim([0 30]);
yticks(0:5:30);

nexttile;
plot(alphaFactors,alphaRho,'-o','LineWidth',1.3); xline(1,'k:');
xlabel('Confidence weight mult.'); ylabel('Spearman \rho with test abs. error');
legend('\alpha_D','\alpha_O','\alpha_\xi','\alpha_S','Location','best'); grid on;
% title('(c) Confidence weight sensitivity');

xlim([0.5 1.5]);
xticks(0.5:0.5:1.5);
ylim([0.32 0.40]);
yticks(0.32:0.02:0.4);

nexttile;
plot(betaC,betaRho(:,1),'-o','LineWidth',1.4); hold on;
plot(betaC,betaRho(:,2),'-s','LineWidth',1.4); xline(0.4,'k:');
xlabel('Conf.-comp. weight \beta_C'); ylabel('Spearman \rho');
legend('With confidence','With test absolute error','Location','best'); grid on;

xlim([0. 0.8]);
xticks(0.:0.2:0.8);
ylim([-1 0.5]);
yticks(-1:0.5:0.5);

% title('(d) Mathematical coupling and uncertainty sensitivity');
nexttile;
if nProbe16>0
    plot(rankBudget16,rankImpact16(:,1),'-o','LineWidth',1.4); hold on;
    plot(rankBudget16,rankImpact16(:,2),'-s','LineWidth',1.4);
    plot(rankBudget16,rankImpact16(:,3),'-^','LineWidth',1.4);
    yline(mean(impactEval16),'k--','LineWidth',1.0);
    legend('Vulnerability','Node degree','Training strength','All probes','Location','best');
else
    text(0.5,0.5,'No eligible failure probes','Units','normalized','HorizontalAlignment','center');
end
xlabel('Number of highest-ranked camera probes');
ylabel('Mean local fail. \DeltaMAE (veh·h^{-1})'); grid on;
% title('(e) Equal-budget node-importance ranking for local failure impact');

xlim([0. 40]);
xticks(0.:10:40);
ylim([0 40]);
yticks(0:10:40);

nexttile;
bar(boundaryRMS,'grouped'); xticks(1:2); xticklabels({'One-sided','Two-sided'});
ylabel('Nodal RMS imbalance (veh·h^{-1})'); legend('Proposed','No physics','Observed evidence','Location','best'); grid on;
% title('(f) Physical balance by node incidence type');

ylim([0 60]);
yticks(0:10:60);


applyFigureStyle(fig16,FIG_FONT_NAME,FIG_FONT_SIZE);
saveFigureIfNeeded(fig16,outputFolder,"Figure_16_diagnostic_validation",SAVE_FIGURES);
pause(0.05); drawnow; pause(0.05);
revisionSeconds=toc(revisionTimer);
rng(mainRngAfterPlots);

%% ===================== NUMERICAL REPORT FOR THE MANUSCRIPT ==============

fprintf('\n=== Manuscript data and runtime summary ===\n');
fprintf('Nodes N = %d; directed edges E = %d; camera-equipped nodes = %d\n',N,E,numCameraNodes);
fprintf('Ambiguous directed-pair edge rows excluded from direct matching = %d\n',nnz(~uniquePair));
fprintf('Supervised edges = %d; training = %d; validation = %d; test = %d\n', ...
    numel(observedEdges),numel(trainEdges),numel(valEdges),numel(testEdges));
fprintf('Road classes C = %d; decoder input P = %d\n',numClasses,P);
fprintf('Valid direct speeds = %d; imputed speeds = %d (%.4f%% of edges)\n', ...
    nnz(validSpeed),nnz(~validSpeed),100*nnz(~validSpeed)/E);
fprintf('Primary training time (including epoch evaluation) = %.4f s\n',primaryTrainingSeconds);
fprintf('Additional experiments and figure generation time = %.4f s\n',revisionSeconds);
fprintf('RMSE smoothing window = %d epochs; spatial buffer = %.4f degrees\n',rmseSmoothWindow,spatialBuffer);
fprintf('Train-only 95th percentile q_* = %.6f veh/h\n',q95);
fprintf('Confidence weights: %.2f %.2f %.2f %.2f; uncertainty: %.2f %.2f %.2f\n',alpha,beta);
metricLabels={'Train_RMSE','Train_MAE','Val_RMSE','Val_MAE','Test_RMSE','Test_MAE'};
disp(table(seedList(:),seedMetrics(:,1),seedMetrics(:,2),seedMetrics(:,3),seedMetrics(:,4), ...
    seedMetrics(:,5),seedMetrics(:,6),'VariableNames',[{'Seed'},metricLabels]));
disp(array2table([seedMean;seedSD],'VariableNames',metricLabels,'RowNames',{'Mean','SD'}));
fprintf('Auxiliary training times exclude per-epoch evaluation (not directly comparable to primary time).\n');
disp(table(seedList(:),seedRuntime,'VariableNames',{'Seed','Training_seconds'}));
fprintf('Complete baseline comparison (Figure 14a displays a selected subset):\n');
fullBaselineTable=table(baseNames,baseMetrics(:,1),baseMetrics(:,2), ...
    ismember((1:numel(baseNames))',baseDisplayIdx), ...
    'VariableNames',{'Baseline','Test_RMSE','Test_MAE','Shown_in_Figure_14a'});
disp(fullBaselineTable);
if SAVE_FIGURES
    writetable(fullBaselineTable,fullfile(outputFolder,'Baseline_comparison_all.csv'));
end
disp(table(abNames,abMetrics(:,1),abMetrics(:,2),abDelta(:,1),abDelta(:,2), ...
    'VariableNames',{'Ablation','Test_RMSE','Test_MAE','RMSE_change_pct','MAE_change_pct'}));
fprintf('Paired sign-flip test: %d spatial blocks, 9999 randomizations, Holm-adjusted across comparisons.\n',nSpatialBlocks);
disp(table(comparisonNames,pairedEffect,pairedP,pairedHolm, ...
    'VariableNames',{'Comparison','MAE_minus_proposed','P_block','P_Holm'}));
fprintf('Speed audit: training = %d; held-out = %d measured links\n',numel(speedTrain),numel(speedTest));
disp(array2table(speedFallbackMetrics,'VariableNames',{'RMSE','MAE'},'RowNames',{'Class_median','Class_length'}));
fprintf('Spatial holdout (west/east): training and test counts\n'); disp(spaceCounts);
fprintf('Disjoint trajectory-record audit: A records=%d, B records=%d, training links=%d, test links=%d\n',sourceAuditCounts);
disp(array2table(sourceAuditMetrics,'VariableNames',{'RMSE','MAE'}, ...
    'RowNames',{'Full_source_model_against_B','A_only_model_against_B'}));
fprintf('A-only fit uses no B record counts or rates; B remains an observation-derived reference.\n');
fprintf('Random camera masking: actual removal, retained training links, test RMSE and MAE\n');
disp(table(removalActual(:),retainedTrain,removalMetrics(:,1),removalMetrics(:,2), ...
    'VariableNames',{'Removed_fraction','Training_edges','Test_RMSE','Test_MAE'}));
fprintf('Class-targeted vs equal-count random removal (count, RMSE, MAE)\n');
disp(table(classNames(camClassOrder),classRemoveCount,classRemoval(:,1),classRemoval(:,2), ...
    classRemovalMAE(:,1),classRemovalMAE(:,2),'VariableNames', ...
    {'Road_class','Removed','Targeted_RMSE','Random_RMSE','Targeted_MAE','Random_MAE'}));
fprintf('Vulnerability-failure Spearman rho = %.4f (n=%d cameras)\n',failureRho,numel(probeCam));
fprintf('Pseudo-restoration candidate-score Spearman rho = %.4f (n=%d cameras)\n',restoreRho,numel(restoreNodes));
fprintf('Vulnerability versus degree and training strength rho = %.4f, %.4f\n',nodeRankCorr);
fprintf('Calibration validation MAE, test MAE and test count per bin:\n'); disp([calVal calTest calN]);
fprintf('Fig. 8e: training-target association ranking of displayed features:\n');
disp(table(featureLabels12(:),featureRankScore8(featureRank8(:)), ...
    'VariableNames',{'Feature','Absolute_training_target_Pearson_r'}));
fprintf('Fig. 13e: observed uncertainty range = [%.6f, %.6f]; original grid %d x %d; %d/%d cells occupied.\n', ...
    min(valUncertainty),max(valUncertainty),size(zTopoUncErrGrid,2),size(zTopoUncErrGrid,1), ...
    nnz(isfinite(zTopoUncErrGrid)),numel(zTopoUncErrGrid));
fprintf('Fig. 15c: number of test links by support regime (rows) and exposure (columns):\n'); disp(supportN);
fprintf('Fig. 15e: per-camera mean error change, median and IQR by zone:\n');
disp(table(["Incident";"One-hop";"Remaining"],sum(isfinite(failureByZone),1)', ...
    failureZoneQ25',failureZoneMedian',failureZoneQ75', ...
    'VariableNames',{'Zone','Camera_probes','Q25','Median','Q75'}));
fprintf('Fig. 15f: camera-score rank groups and mean local restoration outcomes:\n');
disp(table(["Low";"Middle";"High"],restoreGroupN,restoreOutcomeGroup(:,1), ...
    restoreOutcomeGroup(:,2),restoreOutcomeGroup(:,3), ...
    'VariableNames',{'Rank_group','Camera_probes','Improved_pct','Unchanged_pct','Worsened_pct'}));
fprintf('Fig. 16a: evaluation against B-record reference by endpoint exposure.\n');
disp(table(sourceExposure16(:),sourceN16,sourceMAE16(:,1),sourceMAE16(:,2), ...
    'VariableNames',{'Exposure','N_test','Full_record_MAE','A_only_MAE'}));
fprintf('Fig. 16c: held-out rank sensitivity; nonzero direct-support channels on test edges = %d/%d.\n', ...
    nnz(alphaTestDirect16),numel(alphaTestDirect16));
disp(array2table([alphaFactors(:),alphaRho], ...
    'VariableNames',{'Multiplier','Alpha_D','Alpha_O','Alpha_xi','Alpha_S'}));
fprintf('Full-network mean absolute change in descriptive confidence for alpha_D (separate numerical audit):\n');
disp([alphaFactors(:),alphaScoreChange(:,1)]);
fprintf('Fig. 16e: equal-budget failure ranking (same %d eligible sampled camera probes).\n',nProbe16);
disp(array2table([rankBudget16(:),rankImpact16], ...
    'VariableNames',{'N_selected','Vulnerability','Degree','Training_strength'}));
fprintf('Vulnerability, degree and training strength versus local failure MAE increase (Spearman rho):\n');
disp(nodeFailureCorr);
fprintf('Uncertainty vs confidence/test-error rho, beta_C=0.40: %.4f / %.4f\n',betaRho(5,:));
fprintf('Uncertainty vs confidence/test-error rho, beta_C=0: %.4f / %.4f\n',betaRho(1,:));
fprintf('Boundary proxy nodes = %d; two-sided nodes = %d\n',nnz(boundaryProxy),nnz(interiorProxy));
fprintf('Camera masking/restoration are endpoint-evidence proxies on recovered trajectories, not actual video recovery.\n');
fprintf('Closure test is frozen-flow imbalance stress, not simulated congestion or rerouting.\n');
fprintf('All evaluation references are observation-derived, not independent traffic counts.\n');

%% ===================== FINAL SUMMARY ===================================

fprintf("\n=== Corrected Summary ===\n");
fprintf("Nodes: %d\n", N);
fprintf("Edges: %d\n", E);
fprintf("Camera nodes: %d\n", numCameraNodes);
fprintf("Processed trajectories: %d\n", processedTraj);
fprintf("Matched direct transitions: %d\n", matchedTransitions);
fprintf("Unmatched transitions: %d\n", unmatchedTransitions);
fprintf("Observed supervised edges: %d\n", numel(observedEdges));
fprintf("Final train loss, raw log-flow MSE: %.6g\n", lossTrainRaw(end));
fprintf("Final validation loss, raw log-flow MSE: %.6g\n", lossValRaw(end));
fprintf("Final test loss, raw log-flow MSE: %.6g\n", lossTestRaw(end));
fprintf("Train RMSE: %.4f veh/h\n", trainRMSE);
fprintf("Validation RMSE: %.4f veh/h\n", valRMSE);
fprintf("Test RMSE: %.4f veh/h\n", testRMSE);
fprintf("Train MAE: %.4f veh/h\n", trainMAE);
fprintf("Validation MAE: %.4f veh/h\n", valMAE);
fprintf("Test MAE: %.4f veh/h\n", testMAE);

if SAVE_FIGURES
    fprintf("Figures saved to folder: %s\n", outputFolder);
end

fprintf("Done.\n");

%% ===================== LOCAL FUNCTIONS =================================

function [trainEdges, valEdges, testEdges] = stratifiedEdgeSplit(observedEdges, qFlow, cameraExposure, trainRatio, valRatio, seed)
    rng(seed);

    observedEdges = observedEdges(:);
    y = log1p(qFlow(observedEdges));
    y(~isfinite(y)) = 0;

    nFlowBins = 6;
    flowEdges = localQuantileVector(y, linspace(0, 1, nFlowBins + 1));
    flowEdges(1) = -inf;
    flowEdges(end) = inf;

    flowBin = discretize(y, flowEdges);
    flowBin(isnan(flowBin)) = 1;

    camBin = round(cameraExposure(observedEdges) * 2) + 1;
    camBin(camBin < 1) = 1;
    camBin(camBin > 3) = 3;

    strata = flowBin(:) * 10 + camBin(:);
    uniqueStrata = unique(strata);

    trainEdges = [];
    valEdges = [];
    testEdges = [];

    for i = 1:numel(uniqueStrata)
        idx = find(strata == uniqueStrata(i));
        idx = idx(randperm(numel(idx)));

        groupEdges = observedEdges(idx);
        ng = numel(groupEdges);

        if ng <= 2
            trainEdges = [trainEdges; groupEdges(:)];
            continue;
        end

        nTrain = max(1, floor(trainRatio * ng));
        nVal = max(1, floor(valRatio * ng));

        if nTrain + nVal >= ng
            nVal = max(0, ng - nTrain - 1);
        end

        nTest = ng - nTrain - nVal;

        trainEdges = [trainEdges; groupEdges(1:nTrain)];

        if nVal > 0
            valEdges = [valEdges; groupEdges(nTrain+1:nTrain+nVal)];
        end

        if nTest > 0
            testEdges = [testEdges; groupEdges(nTrain+nVal+1:end)];
        end
    end

    trainEdges = unique(trainEdges);
    valEdges = unique(valEdges);
    testEdges = unique(testEdges);

    allSplit = [trainEdges; valEdges; testEdges];
    missing = setdiff(observedEdges, allSplit);

    if ~isempty(missing)
        trainEdges = [trainEdges; missing(:)];
    end

    if isempty(valEdges)
        p = trainEdges(randperm(numel(trainEdges), max(1, round(0.1 * numel(trainEdges)))));
        valEdges = p(:);
        trainEdges = setdiff(trainEdges, valEdges);
    end

    if isempty(testEdges)
        p = trainEdges(randperm(numel(trainEdges), max(1, round(0.1 * numel(trainEdges)))));
        testEdges = p(:);
        trainEdges = setdiff(trainEdges, testEdges);
    end
end

function [nodeIDs, times] = parseTrajectoryPoints(pointString)
    if ismissing(pointString)
        nodeIDs = [];
        times = [];
        return;
    end

    s = char(pointString);

    if isempty(s)
        nodeIDs = [];
        times = [];
        return;
    end

    C = textscan(s, "%f-%f", "Delimiter", "_");

    if numel(C) < 2 || isempty(C{1}) || isempty(C{2}) || numel(C{1}) ~= numel(C{2})
        tok = split(string(s), "_");
        two = split(tok, "-");

        if size(two, 2) < 2
            nodeIDs = [];
            times = [];
            return;
        end

        nodeIDs = str2double(two(:, 1));
        times = str2double(two(:, 2));
    else
        nodeIDs = C{1};
        times = C{2};
    end

    valid = isfinite(nodeIDs) & isfinite(times);
    nodeIDs = nodeIDs(valid);
    times = times(valid);
end

function [sinuosity, curvature, bearing] = computeGeometryMetrics(geomString)
    if ismissing(geomString)
        sinuosity = 1;
        curvature = 0;
        bearing = 0;
        return;
    end

    s = string(geomString);

    if strlength(s) == 0
        sinuosity = 1;
        curvature = 0;
        bearing = 0;
        return;
    end

    pts = split(s, "_");
    xy = split(pts, "-");

    if size(xy, 2) < 2 || size(xy, 1) < 2
        sinuosity = 1;
        curvature = 0;
        bearing = 0;
        return;
    end

    lon = str2double(xy(:, 1));
    lat = str2double(xy(:, 2));

    valid = isfinite(lon) & isfinite(lat);
    lon = lon(valid);
    lat = lat(valid);

    if numel(lon) < 2
        sinuosity = 1;
        curvature = 0;
        bearing = 0;
        return;
    end

    segDistKm = haversineKm(lat(1:end-1), lon(1:end-1), lat(2:end), lon(2:end));
    polyDistKm = sum(segDistKm);

    directKm = haversineKm(lat(1), lon(1), lat(end), lon(end));

    if directKm > 1e-9
        sinuosity = polyDistKm / directKm;
    else
        sinuosity = 1;
    end

    bearing = bearingRad(lat(1), lon(1), lat(end), lon(end));

    if numel(lon) >= 3
        b = bearingRad(lat(1:end-1), lon(1:end-1), lat(2:end), lon(2:end));
        db = abs(atan2(sin(diff(b)), cos(diff(b))));
        curvature = mean(db, "omitnan");
    else
        curvature = 0;
    end

    if ~isfinite(sinuosity)
        sinuosity = 1;
    end

    if ~isfinite(curvature)
        curvature = 0;
    end

    if ~isfinite(bearing)
        bearing = 0;
    end
end

function dKm = haversineKm(lat1, lon1, lat2, lon2)
    R = 6371.0088;
    deg = pi / 180;

    lat1 = lat1 * deg;
    lon1 = lon1 * deg;
    lat2 = lat2 * deg;
    lon2 = lon2 * deg;

    dLat = lat2 - lat1;
    dLon = lon2 - lon1;

    a = sin(dLat / 2) .^ 2 + cos(lat1) .* cos(lat2) .* sin(dLon / 2) .^ 2;
    c = 2 * atan2(sqrt(a), sqrt(max(1 - a, 0)));

    dKm = R * c;
end

function b = bearingRad(lat1, lon1, lat2, lon2)
    deg = pi / 180;

    lat1 = lat1 * deg;
    lon1 = lon1 * deg;
    lat2 = lat2 * deg;
    lon2 = lon2 * deg;

    dLon = lon2 - lon1;

    y = sin(dLon) .* cos(lat2);
    x = cos(lat1) .* sin(lat2) - sin(lat1) .* cos(lat2) .* cos(dLon);

    b = atan2(y, x);
end

function nLines = countTextLines(fileName)
    fid = fopen(fileName, "r");

    if fid < 0
        error("Cannot open file: %s", fileName);
    end

    nLines = 0;
    blockSize = 1024 * 1024;

    while ~feof(fid)
        data = fread(fid, blockSize, "*char")';
        nLines = nLines + sum(data == newline);
    end

    fclose(fid);
end

function y = softplusStable(x)
    y = max(x, 0) + log1p(exp(-abs(x)));
end

function y = sigmoidStable(x)
    y = 1 ./ (1 + exp(-x));
end

function x = inverseSoftplus(y)
    y = max(y, 1e-12);
    x = log(expm1(y));

    bad = ~isfinite(x);

    if any(bad)
        x(bad) = log(y(bad) + eps);
    end
end

function p = localPercentile(x, pct)
    x = x(isfinite(x));

    if isempty(x)
        p = NaN;
        return;
    end

    x = sort(x(:));
    n = numel(x);

    if n == 1
        p = x;
        return;
    end

    pos = 1 + (pct / 100) * (n - 1);
    lo = floor(pos);
    hi = ceil(pos);

    if lo == hi
        p = x(lo);
    else
        w = pos - lo;
        p = (1 - w) * x(lo) + w * x(hi);
    end
end

function q = localQuantileVector(x, probs)
    x = x(isfinite(x));
    x = sort(x(:));

    if isempty(x)
        q = nan(size(probs));
        return;
    end

    n = numel(x);
    q = zeros(size(probs));

    for i = 1:numel(probs)
        p = probs(i);
        p = min(max(p, 0), 1);

        pos = 1 + p * (n - 1);
        lo = floor(pos);
        hi = ceil(pos);

        if lo == hi
            q(i) = x(lo);
        else
            w = pos - lo;
            q(i) = (1 - w) * x(lo) + w * x(hi);
        end
    end

    for i = 2:numel(q)
        if q(i) <= q(i-1)
            q(i) = q(i-1) + eps(max(abs(q(i-1)), 1));
        end
    end
end

function y = normalize01(x)
    x = double(x);
    valid = isfinite(x);

    y = zeros(size(x));

    if ~any(valid)
        return;
    end

    xmin = min(x(valid));
    xmax = max(x(valid));

    if xmax <= xmin
        y(valid) = 0;
    else
        y(valid) = (x(valid) - xmin) / (xmax - xmin);
    end

    y(~valid) = 0;
end

function [counts, labels] = groupStringCounts(s)
    s = string(s);
    [labels, ~, id] = unique(s);
    counts = accumarray(id, 1);
end

function [topVals, topIdx] = topK(x, k)
    x = double(x(:));
    k = min(k, numel(x));

    [~, order] = sort(x, "descend");

    topIdx = order(1:k);
    topVals = x(topIdx);
end

function distKm = nearestPointDistanceKmBlock(queryLon, queryLat, refLon, refLat, blockSize)
    nq = numel(queryLon);
    distKm = inf(nq, 1);

    if isempty(refLon)
        distKm(:) = NaN;
        return;
    end

    for i0 = 1:blockSize:nq
        i1 = min(i0 + blockSize - 1, nq);

        qLon = queryLon(i0:i1);
        qLat = queryLat(i0:i1);

        minD = inf(numel(qLon), 1);

        for j0 = 1:blockSize:numel(refLon)
            j1 = min(j0 + blockSize - 1, numel(refLon));

            rLon = refLon(j0:j1);
            rLat = refLat(j0:j1);

            D = pairwiseHaversineKm(qLat, qLon, rLat, rLon);
            minD = min(minD, min(D, [], 2));
        end

        distKm(i0:i1) = minD;
    end
end

function D = pairwiseHaversineKm(latA, lonA, latB, lonB)
    R = 6371.0088;
    deg = pi / 180;

    latA = latA(:) * deg;
    lonA = lonA(:) * deg;
    latB = latB(:)' * deg;
    lonB = lonB(:)' * deg;

    dLat = latB - latA;
    dLon = lonB - lonA;

    A = sin(dLat / 2) .^ 2 + cos(latA) .* cos(latB) .* sin(dLon / 2) .^ 2;
    C = 2 * atan2(sqrt(A), sqrt(max(1 - A, 0)));

    D = R * C;
end

function idx = sampleIndex(idx, maxN)
    idx = idx(:);

    if isempty(idx)
        return;
    end

    if numel(idx) > maxN
        idx = idx(randperm(numel(idx), maxN));
    end
end

function plotPredObservedNoLine(qObs, qPred, trainEdges, valEdges, testEdges)
    maxEach = 4000;

    tr = sampleIndex(trainEdges, maxEach);
    va = sampleIndex(valEdges, maxEach);
    te = sampleIndex(testEdges, maxEach);

    scatter(qObs(tr), qPred(tr), 8, "filled"); hold on;
    scatter(qObs(va), qPred(va), 8, "filled");
    scatter(qObs(te), qPred(te), 8, "filled");

    xlabel("Observed flow (veh·h^{-1})");
    ylabel("Predicted flow (veh·h^{-1})");
    legend(["Train", "Validation", "Test"], "Location", "best");
end

function applyFigureStyle(figHandle, fontName, fontSize)
    ax = findall(figHandle, "Type", "axes");

    for i = 1:numel(ax)
        set(ax(i), ...
            "FontName", fontName, ...
            "FontSize", fontSize, ...
            "LineWidth", 0.8, ...
            "Box", "on");
    end

    txt = findall(figHandle, "Type", "text");

    for i = 1:numel(txt)
        set(txt(i), "FontName", fontName, "FontSize", fontSize);
    end

    lgd = findall(figHandle, "Type", "legend");

    for i = 1:numel(lgd)
        set(lgd(i), "FontName", fontName, "FontSize", fontSize);
    end
    cbar = findall(figHandle, "Type", "colorbar");
    for i = 1:numel(cbar)
        set(cbar(i),"FontName",fontName,"FontSize",fontSize);
        set(cbar(i).Label,"FontName",fontName,"FontSize",fontSize);
    end
    pax = findall(figHandle, "Type", "polaraxes");

    for i = 1:numel(pax)
    set(pax(i), ...
        "FontName", fontName, ...
        "FontSize", fontSize, ...
        "LineWidth", 0.8);
    end
end

function saveFigureIfNeeded(figHandle, outputFolder, baseName, saveFlag)
    if ~saveFlag
        return;
    end

    pngFile = fullfile(outputFolder, baseName + ".png");
    figFile = fullfile(outputFolder, baseName + ".fig");

    try
        exportgraphics(figHandle, pngFile, "Resolution", 300);
    catch
        saveas(figHandle, pngFile);
    end

    try
        savefig(figHandle, figFile);
    catch
    end
end

function [degUnique, nodeCount, cameraShare] = degreeCameraStats(deg, hasCamera)
    deg = double(deg(:));
    hasCamera = logical(hasCamera(:));

    valid = isfinite(deg);
    deg = deg(valid);
    hasCamera = hasCamera(valid);

    degUnique = unique(deg);
    nodeCount = zeros(numel(degUnique), 1);
    cameraShare = zeros(numel(degUnique), 1);

    for i = 1:numel(degUnique)
        idx = deg == degUnique(i);
        nodeCount(i) = nnz(idx);
        cameraShare(i) = mean(double(hasCamera(idx)));
    end
end

function meanByBin = fixedBinMean(x, y, numBins, xmin, xmax)
    x = double(x(:));
    y = double(y(:));

    valid = isfinite(x) & isfinite(y) & x >= xmin & x < xmax;
    x = x(valid);
    y = y(valid);

    bin = floor((x - xmin) / ((xmax - xmin) / numBins)) + 1;
    bin(bin < 1) = 1;
    bin(bin > numBins) = numBins;

    sumY = accumarray(bin, y, [numBins, 1], @sum, NaN);
    countY = accumarray(bin, 1, [numBins, 1], @sum, 0);

    meanByBin = sumY ./ max(countY, 1);
    meanByBin(countY == 0) = NaN;
end

function [xCDF, fCDF] = empiricalCDF(x)
    x = double(x(:));
    x = x(isfinite(x));

    if isempty(x)
        xCDF = NaN;
        fCDF = NaN;
        return;
    end

    xCDF = sort(x);
    n = numel(xCDF);
    fCDF = (1:n)' / n;
end

function [xMid, yMean] = binnedMeanCurve(x, y, numBins)
    x = double(x(:));
    y = double(y(:));

    valid = isfinite(x) & isfinite(y);
    x = x(valid);
    y = y(valid);

    if isempty(x)
        xMid = NaN;
        yMean = NaN;
        return;
    end

    edges = localQuantileVector(x, linspace(0, 1, numBins + 1));
    edges(1) = -inf;
    edges(end) = inf;

    bin = discretize(x, edges);

    xMid = nan(numBins, 1);
    yMean = nan(numBins, 1);

    for b = 1:numBins
        idx = bin == b;

        if any(idx)
            xMid(b) = mean(x(idx), "omitnan");
            yMean(b) = mean(y(idx), "omitnan");
        end
    end
end

function [xMid, q25, q50, q75] = binnedQuantileCurve(x, y, numBins)
    x = double(x(:));
    y = double(y(:));

    valid = isfinite(x) & isfinite(y);
    x = x(valid);
    y = y(valid);

    if isempty(x)
        xMid = NaN;
        q25 = NaN;
        q50 = NaN;
        q75 = NaN;
        return;
    end

    edges = localQuantileVector(x, linspace(0, 1, numBins + 1));
    edges(1) = -inf;
    edges(end) = inf;

    bin = discretize(x, edges);

    xMid = nan(numBins, 1);
    q25 = nan(numBins, 1);
    q50 = nan(numBins, 1);
    q75 = nan(numBins, 1);

    for b = 1:numBins
        idx = bin == b;

        if any(idx)
            xMid(b) = mean(x(idx), "omitnan");
            q25(b) = localPercentile(y(idx), 25);
            q50(b) = localPercentile(y(idx), 50);
            q75(b) = localPercentile(y(idx), 75);
        end
    end
end

function [xCenters, yCenters, zGrid] = twoDimensionalBinnedMeanGrid(x, y, z, nx, ny, yRange)
    x = double(x(:));
    y = double(y(:));
    z = double(z(:));

    valid = isfinite(x) & isfinite(y) & isfinite(z);
    x = x(valid);
    y = y(valid);
    z = z(valid);

    if isempty(x)
        xCenters = nan(nx, 1);
        yCenters = nan(ny, 1);
        zGrid = nan(ny, nx);
        return;
    end

    xmin = min(x);
    xmax = max(x);
    ymin = min(y);
    ymax = max(y);
    if nargin>=6 && ~isempty(yRange)
        ymin=yRange(1);
        ymax=yRange(2);
    end

    if xmax <= xmin
        xmax = xmin + eps(max(abs(xmin), 1));
    end
    if ymax <= ymin
        ymax = ymin + eps(max(abs(ymin), 1));
    end

    xEdges = linspace(xmin, xmax, nx + 1);
    yEdges = linspace(ymin, ymax, ny + 1);

    xCenters = 0.5 * (xEdges(1:end-1) + xEdges(2:end));
    yCenters = 0.5 * (yEdges(1:end-1) + yEdges(2:end));

    xb = discretize(x, xEdges);
    yb = discretize(y, yEdges);

    xb(x == xmax) = nx;
    yb(y == ymax) = ny;

    zGrid = nan(ny, nx);

    for ix = 1:nx
        for iy = 1:ny
            idx = xb == ix & yb == iy;
            if any(idx)
                zGrid(iy, ix) = mean(z(idx), "omitnan");
            end
        end
    end
end

function [thetaMid, yMean] = circularBinnedMean(theta, y, numBins)
    theta = double(theta(:));
    y = double(y(:));

    valid = isfinite(theta) & isfinite(y);
    theta = theta(valid);
    y = y(valid);

    theta = mod(theta, 2*pi);
    edges = linspace(0, 2*pi, numBins + 1);

    thetaMid = 0.5 * (edges(1:end-1) + edges(2:end))';
    yMean = nan(numBins, 1);

    bin = discretize(theta, edges);

    for b = 1:numBins
        idx = bin == b;
        if any(idx)
            yMean(b) = mean(y(idx), "omitnan");
        end
    end

    if any(isnan(yMean))
        yMean = fillmissing(yMean, "nearest");
    end
end

function [lags, ac] = localAutocorr(x, maxLag)
    x = double(x(:));
    x(~isfinite(x)) = NaN;
    mu = mean(x, "omitnan");
    x = x - mu;
    x(~isfinite(x)) = 0;

    denom = sum(x .^ 2);
    lags = (0:maxLag)';
    ac = zeros(numel(lags), 1);

    if denom <= 0
        ac(:) = NaN;
        return;
    end

    for i = 1:numel(lags)
        L = lags(i);
        if L == 0
            ac(i) = 1;
        else
            ac(i) = sum(x(1:end-L) .* x(1+L:end)) / denom;
        end
    end
end

function [lags, cc] = localCrossCorr(x, y, maxLag)
    x = double(x(:));
    y = double(y(:));

    x(~isfinite(x)) = NaN;
    y(~isfinite(y)) = NaN;

    x = x - mean(x, "omitnan");
    y = y - mean(y, "omitnan");

    x(~isfinite(x)) = 0;
    y(~isfinite(y)) = 0;

    lags = (-maxLag:maxLag)';
    cc = zeros(numel(lags), 1);

    denom = sqrt(sum(x .^ 2) * sum(y .^ 2));

    if denom <= 0
        cc(:) = NaN;
        return;
    end

    for i = 1:numel(lags)
        L = lags(i);

        if L < 0
            La = abs(L);
            cc(i) = sum(x(1+La:end) .* y(1:end-La)) / denom;
        elseif L > 0
            cc(i) = sum(x(1:end-L) .* y(1+L:end)) / denom;
        else
            cc(i) = sum(x .* y) / denom;
        end
    end
end

function C = localCorrMatrix(X)
    X = double(X);
    X(~isfinite(X)) = NaN;

    [~, p] = size(X);
    C = eye(p);

    for i = 1:p
        xi = X(:, i);
        for j = i+1:p
            xj = X(:, j);
            valid = isfinite(xi) & isfinite(xj);

            if nnz(valid) < 3
                cij = NaN;
            else
                a = xi(valid) - mean(xi(valid));
                b = xj(valid) - mean(xj(valid));
                denom = sqrt(sum(a .^ 2) * sum(b .^ 2));
                if denom > 0
                    cij = sum(a .* b) / denom;
                else
                    cij = NaN;
                end
            end

            C(i, j) = cij;
            C(j, i) = cij;
        end
    end
end

function y = reluStable(x)
    y = max(x, 0);
end

function [yHat, cache] = decoderForward(X, W1, b1, W2, b2, dropoutRate, useDropout)
    Z1 = X * W1 + b1;
    H1 = reluStable(Z1);

    if useDropout && dropoutRate > 0
        dropoutMask = double(rand(size(H1)) > dropoutRate) / max(1 - dropoutRate, eps);
        H1Used = H1 .* dropoutMask;
    else
        dropoutMask = ones(size(H1));
        H1Used = H1;
    end

    z = H1Used * W2 + b2;
    yHat = softplusStable(z);
    dy_dz = sigmoidStable(z);

    cache.Z1 = Z1;
    cache.H1 = H1;
    cache.H1Used = H1Used;
    cache.dropoutMask = dropoutMask;
    cache.z = z;
    cache.dy_dz = dy_dz;
end

function [param, mState, vState] = adamUpdate(param, grad, mState, vState, step, lr, beta1, beta2, epsAdam)
    mState = beta1 * mState + (1 - beta1) * grad;
    vState = beta2 * vState + (1 - beta2) * (grad .^ 2);

    mHat = mState / (1 - beta1 ^ step);
    vHat = vState / (1 - beta2 ^ step);

    param = param - lr * mHat ./ (sqrt(vHat) + epsAdam);
end

function [qFit,model] = revisionTrain(X, targetY, trainEdges, M_cons, nodeConsWeight, ...
    flowLogScale, qScalePhys, cfg, randomState)
% Exact original MLP gradient/update kernel, without auxiliary epoch plots.
rng(randomState);
P = size(X,2); N = size(M_cons,1);
trainEdges = trainEdges(:);
assert(~isempty(trainEdges),'Empty training set in sensitivity experiment.');
numTrainEdges = numel(trainEdges);
NUM_EPOCHS = cfg.epochs; HIDDEN_DIM = cfg.hidden; MINI_BATCH_SIZE = cfg.batch;
INIT_WEIGHT_SCALE = cfg.init; LEARNING_RATE = cfg.lr; LAMBDA_PHYS = cfg.phys;
L2_REG = cfg.l2; DROPOUT_RATE = cfg.dropout; INPUT_NOISE_STD = cfg.noise;
ADAM_BETA1 = cfg.beta1; ADAM_BETA2 = cfg.beta2; ADAM_EPS = cfg.adamEps;
numMiniBatches = max(1,ceil(numTrainEdges/MINI_BATCH_SIZE));
% Randomly initialized hidden layer.
W1 = INIT_WEIGHT_SCALE * randn(P, HIDDEN_DIM);
b1 = zeros(1, HIDDEN_DIM);

W2 = INIT_WEIGHT_SCALE * randn(HIDDEN_DIM, 1);
meanTrainTarget = mean(targetY(trainEdges));
b2 = inverseSoftplus(max(meanTrainTarget, 1e-4));

% Adam states.
mW1 = zeros(size(W1));
vW1 = zeros(size(W1));
mb1 = zeros(size(b1));
vb1 = zeros(size(b1));

mW2 = zeros(size(W2));
vW2 = zeros(size(W2));
mb2 = 0;
vb2 = 0;

adamStep = 0;




for epoch = 1:NUM_EPOCHS
    lr = LEARNING_RATE * 0.5 * (1 + cos(pi * (epoch - 1) / NUM_EPOCHS));

    shuffledTrainEdges = trainEdges(randperm(numTrainEdges));

    epochTrainLossSum = 0;
    epochPhysLossSum = 0;
    epochTotalLossSum = 0;
    epochGradNormSum = 0;

    for mb = 1:numMiniBatches
        batchStart = (mb - 1) * MINI_BATCH_SIZE + 1;
        batchEnd = min(mb * MINI_BATCH_SIZE, numTrainEdges);
        batchEdges = shuffledTrainEdges(batchStart:batchEnd);
        batchSize = numel(batchEdges);

        % Mini-batch input with small random perturbation.
        Xb = X(batchEdges, :);
        if INPUT_NOISE_STD > 0
            noiseMask = ones(size(Xb));
            noiseMask(:, 1) = 0; % do not perturb intercept
            Xb = Xb + INPUT_NOISE_STD * randn(size(Xb)) .* noiseMask;
        end

        yb = targetY(batchEdges);

        % -------------------------- Forward pass --------------------------
        Z1 = Xb * W1 + b1;
        H1 = reluStable(Z1);

        if DROPOUT_RATE > 0
            dropoutMask = double(rand(size(H1)) > DROPOUT_RATE) / max(1 - DROPOUT_RATE, eps);
            H1Drop = H1 .* dropoutMask;
        else
            dropoutMask = ones(size(H1));
            H1Drop = H1;
        end

        zBatch = H1Drop * W2 + b2;
        yHatBatch = softplusStable(zBatch);
        dy_dzBatch = sigmoidStable(zBatch);

        batchResidual = yHatBatch - yb;
        trainLossBatch = mean(batchResidual .^ 2);

        % ----------------------- Physics regularization -------------------

        if LAMBDA_PHYS > 0
        [yHatAllTrainMode, cacheAllTrainMode] = decoderForward( ...
            X, W1, b1, W2, b2, 0, false);

        expoArg = min(yHatAllTrainMode * flowLogScale, 30);
        qHatVehPerHour = expm1(expoArg);
        dq_dy = flowLogScale * exp(expoArg);

        consResidual = nodeConsWeight .* ((M_cons * qHatVehPerHour) / qScalePhys);
        physLoss = mean(consResidual .^ 2);

        else
            physLoss=0;
        end

        totalLossBatch = trainLossBatch + ...
                         LAMBDA_PHYS * physLoss + ...
                         L2_REG * (sum(W1(:) .^ 2) + sum(W2(:) .^ 2) + sum(b1(:) .^ 2) + b2 .^ 2);

        % ------------------------- Backpropagation ------------------------
        gradYBatch = zeros(batchSize, 1);
        gradYBatch(:) = (2 / batchSize) * batchResidual;

        gradZBatch = gradYBatch .* dy_dzBatch;

        gradW2 = H1Drop' * gradZBatch;
        gradb2 = sum(gradZBatch);

        gradH1Drop = gradZBatch * W2';
        gradH1 = gradH1Drop .* dropoutMask;
        gradZ1 = gradH1 .* double(Z1 > 0);

        gradW1 = Xb' * gradZ1;
        gradb1 = sum(gradZ1, 1);

        % Physics gradient through full-graph decoder.
        if LAMBDA_PHYS > 0
        gradPhysQ = (2 / N) * ...
            (M_cons' * (nodeConsWeight .^ 2 .* ((M_cons * qHatVehPerHour) / qScalePhys))) ...
            / qScalePhys;

        gradPhysY = gradPhysQ .* dq_dy;
        gradPhysZ = gradPhysY .* cacheAllTrainMode.dy_dz;

        gradPhysW2 = cacheAllTrainMode.H1' * gradPhysZ;
        gradPhysb2 = sum(gradPhysZ);

        gradPhysH1 = gradPhysZ * W2';
        gradPhysZ1 = gradPhysH1 .* double(cacheAllTrainMode.Z1 > 0);

        gradPhysW1 = X' * gradPhysZ1;
        gradPhysb1 = sum(gradPhysZ1, 1);

        else
            gradPhysW1=zeros(size(W1)); gradPhysb1=zeros(size(b1));
            gradPhysW2=zeros(size(W2)); gradPhysb2=0;
        end

        gradW1 = gradW1 + LAMBDA_PHYS * gradPhysW1 + 2 * L2_REG * W1;
        gradb1 = gradb1 + LAMBDA_PHYS * gradPhysb1 + 2 * L2_REG * b1;
        gradW2 = gradW2 + LAMBDA_PHYS * gradPhysW2 + 2 * L2_REG * W2;
        gradb2 = gradb2 + LAMBDA_PHYS * gradPhysb2 + 2 * L2_REG * b2;

        gradNorm = sqrt( ...
            sum(gradW1(:) .^ 2) + ...
            sum(gradb1(:) .^ 2) + ...
            sum(gradW2(:) .^ 2) + ...
            gradb2 .^ 2);

        % --------------------------- Adam update --------------------------
        adamStep = adamStep + 1;

        [W1, mW1, vW1] = adamUpdate(W1, gradW1, mW1, vW1, adamStep, lr, ADAM_BETA1, ADAM_BETA2, ADAM_EPS);
        [b1, mb1, vb1] = adamUpdate(b1, gradb1, mb1, vb1, adamStep, lr, ADAM_BETA1, ADAM_BETA2, ADAM_EPS);
        [W2, mW2, vW2] = adamUpdate(W2, gradW2, mW2, vW2, adamStep, lr, ADAM_BETA1, ADAM_BETA2, ADAM_EPS);
        [b2, mb2, vb2] = adamUpdate(b2, gradb2, mb2, vb2, adamStep, lr, ADAM_BETA1, ADAM_BETA2, ADAM_EPS);

        epochTrainLossSum = epochTrainLossSum + trainLossBatch * batchSize;
        epochPhysLossSum = epochPhysLossSum + physLoss;
        epochTotalLossSum = epochTotalLossSum + totalLossBatch;
        epochGradNormSum = epochGradNormSum + gradNorm;
    end

end
[yHat, ~] = decoderForward(X,W1,b1,W2,b2,0,false);
qFit = expm1(min(yHat*flowLogScale,30));
model = struct('W1',W1,'b1',b1,'W2',W2,'b2',b2);
end


function m = revisionMetrics(pred,ref)

pred=pred(:); ref=ref(:);
if isempty(ref)||numel(pred)~=numel(ref)||any(~isfinite(pred))||any(~isfinite(ref))
    m=[NaN NaN]; return;
end
r=pred-ref; m=[sqrt(mean(r.^2)),mean(abs(r))];
end

function pred=revisionClassMedian(q,c,tr,nc)
tr=tr(:); tr=tr(isfinite(q(tr)));
if isempty(tr), pred=nan(size(q)); return; end
med=median(q(tr)); pred=repmat(med,numel(q),1);
for k=1:nc
    use=tr(c(tr)==k);
    if ~isempty(use), pred(c==k)=median(q(use)); end
end
end

function pred=revisionIDW(lon,lat,q,tr,te,k)

tr=tr(:); te=te(:); k=min(k,numel(tr)); pred=nan(numel(te),1);
if k<1, return; end
for i=1:128:numel(te)
    jj=i:min(i+127,numel(te)); ix=te(jj);
    D=pairwiseHaversineKm(lat(ix),lon(ix),lat(tr),lon(tr));
    [d,idx]=mink(D,k,2); v=reshape(q(tr(idx)),size(idx));
    w=1./max(d,1e-6).^2;
    coincident=d<=1e-6;
    rows=any(coincident,2); w(rows,:)=double(coincident(rows,:));
    pred(jj)=sum(w.*v,2)./sum(w,2);
end
end

function [effect,p,pHolm,nBlocks]=revisionPairedBlocks(pred,refPred,ref,blockID,nPerm,seed)

rng(seed); nModels=size(pred,2); nBlocks=max(blockID);
effect=nan(nModels,1); p=effect; pHolm=effect;
if isempty(blockID)||nBlocks<2, return; end
D=abs(pred-ref(:))-abs(refPred(:)-ref(:));
S=zeros(nBlocks,nModels); good=all(isfinite(D),1);
for j=find(good)
    S(:,j)=accumarray(blockID,D(:,j),[nBlocks,1],@sum,0);
    effect(j)=mean(D(:,j));
end
obs=abs(sum(S,1)); hits=zeros(1,nModels);
for k=1:256:nPerm
    nr=min(256,nPerm-k+1);
    signs=2*(rand(nr,nBlocks)>=0.5)-1;
    stat=abs(signs*S);
    hits=hits+sum(stat>=obs-1e-12,1);
end
p(good)=(hits(good)+1)/(nPerm+1);
ix=find(isfinite(p)); [ps,ord]=sort(p(ix)); sortedIx=ix(ord);
adj=min(1,cummax(ps.*(numel(ps):-1:1)'));
pHolm(sortedIx)=adj;
end

function pred=revisionGeometrySpeed(q,c,len,tr,base,nc)

pred=base;
for k=1:nc
    ix=tr(c(tr)==k & isfinite(len(tr)));
    if numel(ix)<15, continue; end
    cuts=localQuantileVector(len(ix),[0 1/3 2/3 1]);
    cuts(1)=-inf; cuts(end)=inf;
    ci=find(c==k & isfinite(len));
    b=discretize(len(ci),cuts); bt=discretize(len(ix),cuts);
    for j=1:3
        use=ix(bt==j);
        if numel(use)>=5, pred(ci(b==j))=median(q(use)); end
    end
end
end

function [xx,yy,sc,ex,sup]=revisionFeatures(R,q,tr,cam,rate,fixedScaler)

tr=tr(:); E=R.E;
if isempty(fixedScaler)
    assert(~isempty(tr),'No training edges remain.');
    q95=localPercentile(q(tr),95);
    if ~isfinite(q95)||q95<=0, q95=max(q(tr)); end
    if ~isfinite(q95)||q95<=0, q95=1; end
    sc.logScale=log1p(q95); sc.physScale=q95+1;
else
    sc=fixedScaler;
end
known=zeros(E,1); known(tr)=q(tr);
yn=log1p(known)/sc.logScale;
s=double(known>0);
ex=0.5*(double(cam(R.o))+double(cam(R.d)));
sup=R.Ar*s;
F=[R.geom,ex,rate(R.o)/sc.physScale,rate(R.d)/sc.physScale, ...
    R.Ar*yn,R.Down*yn,R.Up*yn,sup,R.Down*s,R.Up*s,R.ndeg];
F(~isfinite(F))=0;
if isempty(fixedScaler)
    sc.mu=mean(F(tr,:),1); sc.sd=std(F(tr,:),0,1); sc.sd(sc.sd<1e-12)=1;
end
Z=(F-sc.mu)./sc.sd; Z(~isfinite(Z))=0;
xx=[ones(E,1),Z,R.C]; yy=log1p(q)/sc.logScale; yy(~isfinite(yy))=0;
end

function [q,tr,cam,rate]=revisionMask(R,removed)

cam=R.cam; cam(removed)=false;
rate=R.rate; rate(~cam)=0;
removedMask=false(numel(cam),1); removedMask(removed)=true;
affected=removedMask(R.o)|removedMask(R.d);
tr=R.train(~affected(R.train));
q=zeros(R.E,1); q(tr)=R.q(tr);
end

function [pred,model,sc,q,tr,cam,rate,ex,sup]=revisionCameraFit(R,removed,cfg,seed)
[q,tr,cam,rate]=revisionMask(R,removed);
ex=0.5*(double(cam(R.o))+double(cam(R.d)));
mask=false(R.E,1); mask(tr)=true; sup=R.Ar*double(mask);
if isempty(tr)

    pred=nan(R.E,1); model=[]; sc=[];
    warning('Camera masking removed all training evidence.'); return;
end
[xx,yy,sc,ex,sup]=revisionFeatures(R,q,tr,cam,rate,[]);
[pred,model]=revisionTrain(xx,yy,tr,R.M,R.w,sc.logScale,sc.physScale,cfg,seed);
end

function q=revisionPredict(xx,model,logScale)
if isempty(model), q=nan(size(xx,1),1); return; end
[y,~]=decoderForward(xx,model.W1,model.b1,model.W2,model.b2,0,false);
q=expm1(min(y*logScale,30));
end

function q=revisionCorrupt(R,fraction,mode,seed)

rng(seed); tr=R.train;
counts=zeros(R.E,1); counts(tr)=round(R.count(tr));

raw=fraction*counts(tr); lost=floor(raw)+(rand(numel(tr),1)<raw-floor(raw));
if mode==1
    counts(tr)=counts(tr)-lost;
else
    add=zeros(R.E,1); take=false(R.E,1); take(tr)=true;
    for k=1:numel(tr)
        if lost(k)==0, continue; end
        e=tr(k); nb=find(R.A(e,:)); nb=nb(take(nb)); nb=nb(:);
        if isempty(nb), continue; end
        dest=nb(randi(numel(nb)));
        counts(e)=counts(e)-lost(k); add(dest)=add(dest)+lost(k);
    end
    counts=counts+add;
end
q=counts/R.dayHours;
end

function ix=revisionRankSample(eligible,score,nmax)
eligible=eligible(:); eligible=eligible(isfinite(score(eligible)));
[~,i]=sort(score(eligible),'ascend'); eligible=eligible(i);
if isempty(eligible), ix=zeros(0,1); return; end
ix=eligible(unique(round(linspace(1,numel(eligible),min(nmax,numel(eligible))))));
ix=ix(:);
end

function rho=revisionSpearman(x,y)

x=x(:); y=y(:); ok=isfinite(x)&isfinite(y); x=x(ok); y=y(ok);
if numel(x)<3, rho=NaN; return; end
rx=revisionRanks(x); ry=revisionRanks(y);
rx=rx-mean(rx); ry=ry-mean(ry); den=sqrt(sum(rx.^2)*sum(ry.^2));
if den<=eps, rho=NaN; else, rho=sum(rx.*ry)/den; end
end

function r=revisionRanks(x)
[s,i]=sort(x(:)); r=zeros(size(s)); k=1;
while k<=numel(s)
    j=k; while j<numel(s)&&s(j+1)==s(k), j=j+1; end
    r(i(k:j))=(k+j)/2; k=j+1;
end
end


function w=revisionTopMembership(score,k)

score=score(:); w=zeros(size(score));
valid=find(isfinite(score)); k=min(k,numel(valid));
if k<1, return; end
sorted=sort(score(valid),'descend'); cutoff=sorted(k);
above=isfinite(score)&score>cutoff; tied=isfinite(score)&score==cutoff;
w(above)=1;
if any(tied), w(tied)=(k-nnz(above))/nnz(tied); end
end


function [xe,ye,Z,counts]=revisionAdaptiveMeanGrid(x,y,z,yRange)

x=x(:); y=y(:); z=z(:);
ok=isfinite(x)&isfinite(y)&isfinite(z)&y>=yRange(1)&y<=yRange(2);
x=x(ok); y=y(ok); z=z(ok);
if isempty(x)
    xe=[-0.5 0.5]; ye=yRange(:)'; Z=NaN; counts=0; return;
end
for nb=[8 6 5 4]

    xq=arrayfun(@(k)localPercentile(x,100*k/nb),1:nb-1);
    xe=unique([min(x)-0.5 floor(xq)+0.5 max(x)+0.5]);
    xe=xe(:)';
    yq=arrayfun(@(k)localPercentile(y,100*k/nb),1:nb-1);
    yq=yq(yq>min(y)&yq<max(y)&yq>yRange(1)&yq<yRange(2));
    ye=unique([yRange(1) yq(:)' yRange(2)]);
    xb=discretize(x,xe); yb=discretize(y,ye);
    counts=accumarray([yb xb],1,[numel(ye)-1 numel(xe)-1],@sum,0);
    if nnz(counts)/numel(counts)>=0.8 || nb==4, break; end
end
sums=accumarray([yb xb],z,size(counts),@sum,0);
Z=nan(size(counts)); populated=counts>0; Z(populated)=sums(populated)./counts(populated);
end
