// Writes the Arrow files in this folder. Run it from here, with a checkout of axiotypic-dotnet beside this repository:
// dotnet run --file WriteFiles.cs
#:property PublishAot=false
#:project ../../../../../axiotypic-dotnet/numerics/src/Axiotypic.DataFrames.Arrow/Axiotypic.DataFrames.Arrow.csproj
#:project ../../../../../axiotypic-dotnet/numerics/src/Axiotypic.DataFrames.Spss/Axiotypic.DataFrames.Spss.csproj

using Axiotypic;
using Axiotypic.DataFrames;
using Axiotypic.DataFrames.Arrow;
using Axiotypic.DataFrames.Spss;
using Axiotypic.Numerics;

// Seven invented replies, with a column of reasons for missing answers.
using (var file = File.OpenRead("../../../../../axiotypic-dotnet/numerics/samples/SpssSurvey/survey.sav"))
{
    Write("survey", SpssFrames.Read(file).Frame);
}

// The second row is missing in every column that allows it.
var leapDay = new DateTime(2024, 2, 29, 9, 30, 0, DateTimeKind.Utc);
var later = leapDay.AddDays(1);
ReadOnlyDataFrame typed =
[
    new ReadOnlySeries<int>([3, 1, 2], "row"),
    // The labels are not in the order of the codes, no row has 4 or 2, and the missing answer has a label.
    new ReadOnlySeries<NaInt<int>>([5, NaInt<int>.Na, 1], "often", null,
        [new(5, "Always"), new(4, "Often"), new(1, "Never"), new(2, "Rarely"), new(NaInt<int>.Na, "Not asked")]),
    new ReadOnlySeries<NaValue<string>>(["high", default, "low"], "grade",
        ReadOnlyCategorySet.CreateOrdered<NaValue<string>>("low", "medium", "high", "top"),
        [new("top", "Best"), new("low", "Below target"), new("medium", "On target"), new("high", "Above target")]),
    // Ordered numbers without labels.
    new ReadOnlySeries<NaInt<int>>([20, NaInt<int>.Na, 10], "band",
        ReadOnlyCategorySet.CreateOrdered<NaInt<int>>(10, 20, 30)),
    new ReadOnlySeries<NaValue<string>>(["n", default, "y"], "consent", null, [new("y", "Yes"), new("n", "No")]),
    // Blank text is not a missing answer.
    new ReadOnlySeries<NaValue<string>>(["", default, "seen"], "note"),
    new ReadOnlySeries<NaValue<bool>>([true, default, false], "member", null,
        [new(true, "Member"), new(false, "Guest")]),
    new ReadOnlySeries<double>([1.5, double.NaN, double.PositiveInfinity], "score", null,
        [new(1.5, "Lowest"), new(double.PositiveInfinity, "Off the scale")]),
    // 0.1 has another value in 32 bits than in 64.
    new ReadOnlySeries<float>([0.1f, float.NaN, 0.2f], "rate", null, [new(0.1f, "Tenth"), new(0.2f, "Fifth")]),
    new ReadOnlySeries<NaValue<decimal>>([1.20m, default, -0.05m], "amount", null,
        [new(1.20m, "Fee"), new(-0.05m, "Refund")]),
    new ReadOnlySeries<NaValue<DateOnly>>([DateOnly.FromDateTime(leapDay), default, DateOnly.FromDateTime(later)],
        "visit", null, [new(DateOnly.FromDateTime(leapDay), "Leap day"), new(DateOnly.FromDateTime(later), "Next day")]),
    new ReadOnlySeries<NaValue<DateTime>>([leapDay, default, later], "start", null,
        [new(leapDay, "First session"), new(later, "Second session")]),
    new ReadOnlySeries<NaValue<DateTimeOffset>>([Abroad(leapDay), default, Abroad(later)], "arrival", null,
        [new(Abroad(leapDay), "First arrival"), new(Abroad(later), "Second arrival")]),
    new ReadOnlySeries<NaInt<DateTime64>>([new DateTime64(leapDay), NaInt<DateTime64>.Na, new DateTime64(later)],
        "saved", null, [new(new DateTime64(leapDay), "First save"), new(new DateTime64(later), "Second save")]),
    // Too large for a double.
    new ReadOnlySeries<NaInt<long>>([9007199254740993, NaInt<long>.Na, 0], "large", null,
        [new(9007199254740993, "Largest"), new(0, "Zero")]),
];
Write("typed", typed);
Write("empty", typed.TakeRows([]));

// .NET counts time in ticks of 100 nanoseconds. In each column, the times or labels differ by one or two of them.
var ticks = leapDay.AddTicks(1234567);
var epoch = new DateTime(1970, 1, 1);
Write("precise",
[
    new ReadOnlySeries<NaValue<DateTime>>([ticks, default, ticks.AddTicks(1)], "start", null,
        [new(ticks, "First"), new(ticks.AddTicks(1), "Second")]),
    new ReadOnlySeries<NaValue<DateTimeOffset>>([Abroad(ticks), default, Abroad(ticks.AddTicks(1))], "arrival", null,
        [new(Abroad(ticks), "First"), new(Abroad(ticks.AddTicks(1)), "Second")]),
    new ReadOnlySeries<NaValue<DateTime>>([epoch.AddTicks(-1), default, epoch.AddTicks(1)], "epoch", null,
        [new(epoch.AddTicks(-1), "First"), new(epoch.AddTicks(1), "Second")]),
    // No row has the label with a seventh decimal place, so .NET writes this column in microseconds.
    new ReadOnlySeries<NaValue<DateTime>>([leapDay, default, later], "whole", null,
        [new(leapDay, "First"), new(leapDay.AddTicks(1), "Between"), new(later, "Second")]),
]);

static DateTimeOffset Abroad(DateTime time) => new DateTimeOffset(time).ToOffset(TimeSpan.FromHours(2));

static void Write(string name, ReadOnlyDataFrame frame)
{
    using var file = File.Create(name + ".arrow");
    ArrowFrame.WriteFile(frame, file);
}
