let accuracyChart = null;

let matrixChart = null;


async function runEvaluation() {

    const button = document.getElementById("runBtn");

    const status = document.getElementById("status");

    button.disabled = true;

    button.innerText = "Running Model...";

    status.innerText = "Connecting to Python API...";


    try {

        // API CONNECTION

        const response = await fetch("/api/evaluate");

        const data = await response.json();

        if (!response.ok) {

            throw new Error(data.error || "API request failed");

        }


        // DATASET INFORMATION

        document.getElementById("samples").innerText =
            data.dataset.samples;

        document.getElementById("features").innerText =
            data.dataset.features;

        document.getElementById("training").innerText =
            data.dataset.training_samples;

        document.getElementById("testing").innerText =
            data.dataset.testing_samples;


        // EVALUATION METRICS

        document.getElementById("accuracy").innerText =
            (data.metrics.accuracy * 100).toFixed(2) + "%";

        document.getElementById("precision").innerText =
            (data.metrics.precision * 100).toFixed(2) + "%";

        document.getElementById("recall").innerText =
            (data.metrics.recall * 100).toFixed(2) + "%";

        document.getElementById("f1").innerText =
            (data.metrics.f1_score * 100).toFixed(2) + "%";

        document.getElementById("roc").innerText =
            data.metrics.roc_auc.toFixed(4);


        // BASELINE VS TUNED ACCURACY

        if (accuracyChart) {

            accuracyChart.destroy();

        }

        accuracyChart = new Chart(

            document.getElementById("accuracyChart"),

            {

                type: "bar",

                data: {

                    labels: ["Baseline", "Tuned Model"],

                    datasets: [{

                        label: "Accuracy",

                        data: [

                            data.baseline_accuracy * 100,

                            data.metrics.accuracy * 100

                        ],

                        backgroundColor: [

                            "#94a3b8",

                            "#16a085"

                        ]

                    }]

                },

                options: {

                    responsive: true,

                    scales: {

                        y: {

                            beginAtZero: true,

                            max: 100

                        }

                    }

                }

            }

        );


        // IMPROVEMENT

        document.getElementById("improvement").innerText =

            "Accuracy Improvement: " +

            (data.improvement >= 0 ? "+" : "") +

            data.improvement + " percentage points";


        // CONFUSION MATRIX

        if (matrixChart) {

            matrixChart.destroy();

        }

        matrixChart = new Chart(

            document.getElementById("matrixChart"),

            {

                type: "bar",

                data: {

                    labels: [

                        "Setosa",

                        "Versicolor",

                        "Virginica"

                    ],

                    datasets: [

                        {

                            label: "Actual Setosa",

                            data: data.confusion_matrix[0],

                            backgroundColor: "#378ADD"

                        },

                        {

                            label: "Actual Versicolor",

                            data: data.confusion_matrix[1],

                            backgroundColor: "#1D9E75"

                        },

                        {

                            label: "Actual Virginica",

                            data: data.confusion_matrix[2],

                            backgroundColor: "#EF9F27"

                        }

                    ]

                },

                options: {

                    responsive: true,

                    scales: {

                        x: {

                            stacked: false

                        }

                    }

                }

            }

        );


        // BEST PARAMETERS

        document.getElementById("parameters").innerText =

            JSON.stringify(

                data.best_parameters,

                null,

                4

            );


        document.getElementById("cvScore").innerText =

            "Best CV Accuracy: " +

            (data.best_cv_accuracy * 100).toFixed(2) + "%";


        // CLASSIFICATION REPORT

        const reportBody = document.getElementById("reportBody");

        reportBody.innerHTML = "";


        for (const [name, values] of Object.entries(

            data.classification_report

        )) {

            if (values && typeof values === "object" && "precision" in values) {

                const row = document.createElement("tr");

                [

                    name,

                    Number(values.precision).toFixed(3),

                    Number(values.recall).toFixed(3),

                    Number(values["f1-score"]).toFixed(3),

                    values.support

                ].forEach(value => {

                    const cell = document.createElement("td");

                    cell.textContent = value;

                    row.appendChild(cell);

                });

                reportBody.appendChild(row);

            }

        }


        status.innerText =

            "Model evaluated successfully! API connection working.";


    }

    catch(error) {

        status.innerText = "Error: " + error.message;

    }

    finally {

        button.disabled = false;

        button.innerText = "Run Model Evaluation";

    }

}